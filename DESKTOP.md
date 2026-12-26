# Desktop physician workspace

[Project report](PROJECT_REPORT.pdf) | [Main research documentation](README.md)

Launch **Mammo.cmd** on the original Windows workstation. On another installation use **python -B mammo.py** from the project root with the prepared Python environment. This entry point runs Hybrid and Blend. The separate **python -m Application** research studio retains its own model selection and evaluation screens.

## Local installation

1. Install Python with Tk, a compatible PyTorch and TorchVision pair and the packages in requirements.txt. Use the environments described in the main README as a guide. Run the following commands from the project root.

~~~powershell
python -m pip install -r requirements.txt
python -m tkinter
~~~

2. Keep the image index and image checkpoints in their repository locations. For the experimental Blend branch, put the [DINOv2 ViT-B/14 backbone](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) in .torch/hub/checkpoints. Verify the checksum documented in the main README. Restore processed Dataset/blend_candidate.pth from your local training run or follow the reproduction steps for train_blend.py. Both branches must be available for image analysis. A fresh clone alone does not contain all models.
3. For local chat, download the [DeepSeek R1 Distill Qwen 7B Q4_K_M file](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/blob/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf) and store it as .local-ai/r1.gguf. Extract the Windows CPU x64 package from [llama.cpp b13722](https://github.com/ggml-org/llama.cpp/releases/tag/b13722) into .local-ai/runtime so llama-server.exe and its supporting DLLs sit directly in that folder. Review upstream licenses. The local launcher uses a private loopback port and an ephemeral key.

| Download | SHA-256 |
| --- | --- |
| GGUF | 731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b |
| CPU x64 ZIP | e0b025142983502f30f3622ba1af6ec7a1488af29b695a440662b4df37d74677 |

## Use and verification

Open a de-identified single-frame grayscale MG DICOM or two distinct views of the same breast. Processed grayscale PNGs are also accepted. Check the detected side and projection. Image pixels stay off the screen. Review the original study separately. Reports are saved under Reports. Use New exam to clear the session. If the language runtime is unavailable, the image report can still run with its own weights.

The optional local test folder uses matching case_NN.dcm and case_NN.json files. The JSON holds reference findings and never enters the prediction prompt. The DICOM integration check expects the original case_08 fixture. Keep fixtures, model downloads and patient materials out of commits.

~~~powershell
python -B -m unittest Application.test_application
python -B mammo.py --chat-test
python -B mammo.py --test --dicom --live
~~~

The first command runs the research studio tests. The other two require the local runtime. The final check also needs the local exam fixture, image weights and indexed images 12 and 13. Run it on the original test workstation. A supplementary learning-curve review can be requested with --deepseek-review during CV training. It reads aggregate training and validation history after the checkpoint is saved and cannot update weights.

The study is exploratory. A correct binary class can coexist with missing findings. Generated text can contain unsupported claims or translation errors. The software provides no patient-specific risk estimate or diagnostic clearance.
