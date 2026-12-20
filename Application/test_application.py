"""Tests use synthetic inputs and mocks; no patient data or trained weights required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main, mock, skipUnless
import io
import json
import importlib.util

from . import core, worker


def prediction(score=0.2, profile="transfer", fingerprint="a" * 64):
    return core.Prediction(profile, score, 0.1, 2, fingerprint)


class CoreTests(TestCase):
    def test_threshold_and_confidence_not_probability(self):
        self.assertEqual(prediction(0.1).label, "Malignant")
        self.assertEqual(prediction(0.09).label, "Nonmalignant")
        self.assertAlmostEqual(prediction().confidence_indicator, 0.1)
        self.assertIsNone(prediction().public_context()["calibrated_confidence"])
        self.assertNotIn("fingerprint", prediction().public_context())
        with self.assertRaises(ValueError):
            prediction(float("nan"))

    def test_all_four_comparison_codes_and_profile_separation(self):
        session = core.EvaluationSession()
        for i, (score, truth, expected) in enumerate(((0.2, "Malignant", "TP"), (0.0, "Nonmalignant", "TN"),
                (0.2, "Nonmalignant", "FP"), (0.0, "Malignant", "FN"))):
            self.assertEqual(session.add(prediction(score, fingerprint=str(i)*64), truth), expected)
        summary = session.summary("transfer")
        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["sensitivity"], 0.5)
        self.assertEqual(summary["specificity"], 0.5)
        self.assertIsNone(session.summary("hybrid")["accuracy"])
        self.assertIsNone(session.summary("hybrid")["sensitivity"])
        with self.assertRaises(ValueError):
            session.add(prediction(0.2, fingerprint="0"*64), "Malignant")

    def test_case_validation_rejects_png_duplicates_and_unconfirmed(self):
        with TemporaryDirectory() as tmp:
            dicom = Path(tmp)/"case.dcm"
            dicom.touch()
            png = Path(tmp)/"case.png"
            png.touch()
            with self.assertRaises(ValueError):
                core.Case("L", str(png), confirmed=True).inputs()
            with self.assertRaises(ValueError):
                core.Case("L", str(dicom), str(dicom), True).inputs()
            with self.assertRaises(ValueError):
                core.Case("L", str(dicom)).inputs()
            with self.assertRaises(ValueError):
                core.Case("", str(dicom), confirmed=True).inputs()
            self.assertEqual(core.Case("L", str(dicom), confirmed=True).inputs(), [("CC", dicom.resolve())])

    def test_isolated_prediction_does_not_send_ground_truth(self):
        with TemporaryDirectory() as tmp, mock.patch.object(core, "RUNTIME", Path(tmp)/"runtime"):
            path = Path(tmp)/"scan.dcm"
            path.touch()
            done = SimpleNamespace(stdout=core.RESULT_PREFIX + json.dumps(prediction().__dict__), returncode=0)
            with mock.patch.object(core.subprocess, "run", return_value=done) as run:
                self.assertEqual(core.run_prediction(core.Case("L", str(path), confirmed=True), "transfer"), prediction())
                args = run.call_args.args[0]
                self.assertNotIn("Malignant", args)
                self.assertNotIn("Nonmalignant", args)
                self.assertEqual(run.call_args.kwargs["cwd"], core.ROOT)
                self.assertEqual(list(core.RUNTIME.iterdir()), [])

    def test_local_request_data_and_answer(self):
        opener = mock.Mock()
        opener.open.return_value = io.BytesIO(json.dumps({"message": {"content": "<think>hidden</think>Answer"}}).encode())
        context = prediction().public_context()
        result = core.ask_local("Explain this result", context, opener=opener)
        self.assertEqual(result, "Answer")
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        body = json.loads(request.data)
        self.assertFalse(body["stream"])
        self.assertEqual(body["keep_alive"], 0)
        self.assertNotIn("fingerprint", body["messages"][1]["content"])
        self.assertNotIn("confidence percentage", body["messages"][1]["content"])

    def test_no_silent_invalid_llm_model(self):
        with self.assertRaises(ValueError):
            core.ask_local("hello", model="unknown", opener=mock.Mock())


class WorkerTests(TestCase):
    @staticmethod
    def fake_dicom(_path, output, _side, view):
        import numpy as np
        from PIL import Image
        offset = 100 if view == "CC" else 300
        Image.fromarray((np.arange(64).reshape(8, 8) * 500 + offset).astype("uint16")).save(output)
        return "same"

    def test_mock_inference_with_two_views_and_cleanup(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cc, mlo = folder/"a.dcm", folder/"b.dcm"
            cc.touch()
            mlo.touch()
            runtime = folder/"runtime"
            with mock.patch.object(worker, "RUNTIME", runtime), mock.patch.object(worker, "dicom_to_png", self.fake_dicom):
                def scorer(paths, cpu, profile):
                    self.assertEqual(profile, "transfer")
                    self.assertTrue(cpu)
                    self.assertTrue(all(p.is_file() for p in paths))
                    return 0.2, 0.1
                result = worker.predict(core.Case("L", str(cc), str(mlo), True), "transfer", True, scorer)
                self.assertEqual(result.label, "Malignant")
                self.assertEqual(result.view_count, 2)
                self.assertEqual(list(runtime.iterdir()), [])
                self.assertTrue(cc.exists() and mlo.exists())

    def test_duplicate_pixels_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a, b = folder/"a.dcm", folder/"b.dcm"
            a.touch()
            b.touch()
            with mock.patch.object(worker, "dicom_to_png", side_effect=lambda p, o, s, v: self.fake_dicom(p, o, s, "CC")):
                with self.assertRaisesRegex(ValueError, "Duplicate image"):
                    worker.prepare_case(core.Case("L", str(a), str(b), True), folder)

    def test_different_patients_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a, b = folder/"a.dcm", folder/"b.dcm"
            a.touch()
            b.touch()
            def convert(p, o, s, v):
                self.fake_dicom(p, o, s, v)
                return v
            with mock.patch.object(worker, "dicom_to_png", side_effect=convert):
                with self.assertRaisesRegex(ValueError, "different patient"):
                    worker.prepare_case(core.Case("L", str(a), str(b), True), folder)

    def test_internal_png_rejects_ordinary_8_bit(self):
        from PIL import Image
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"ordinary.png"
            Image.new("L", (10, 10), 80).save(path)
            with self.assertRaisesRegex(ValueError, "16-bit"):
                worker.png_pixels(path)


    @skipUnless(importlib.util.find_spec("pydicom") is not None and
                (worker.MODEL_SOURCE / "image_processing.py").is_file(),
                "requires pydicom and repository image_processing.py")
    def test_real_synthetic_dicom_conversion(self):
        import numpy as np
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, DigitalMammographyXRayImageStorageForPresentation, generate_uid
        with TemporaryDirectory() as tmp:
            source, target = Path(tmp)/"synthetic.dcm", Path(tmp)/"prepared.png"
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = DigitalMammographyXRayImageStorageForPresentation
            meta.MediaStorageSOPInstanceUID = generate_uid()
            ds = FileDataset(str(source), {}, file_meta=meta, preamble=b"\x00"*128)
            ds.SOPClassUID = meta.MediaStorageSOPClassUID
            ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            ds.Modality = "MG"
            ds.PatientID = "synthetic"
            ds.ImageLaterality, ds.ViewPosition = "L", "CC"
            ds.PhotometricInterpretation = "MONOCHROME1"
            ds.Rows = ds.Columns = 32
            ds.SamplesPerPixel = 1
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
            ds.PixelData = (np.arange(1024).reshape(32, 32)*4).astype("<u2").tobytes()
            ds.save_as(source, enforce_file_format=True)
            self.assertEqual(worker.dicom_to_png(source, target, "L", "CC"), "synthetic")
            self.assertEqual(len(worker.png_pixels(target)), 64)
            with self.assertRaisesRegex(ValueError, "laterality"):
                worker.dicom_to_png(source, target, "R", "CC")


if __name__ == "__main__":
    main()
