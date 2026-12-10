function download_cbis_csvs()
% Download official TCIA annotations, not DICOM images.
root = fullfile(fileparts(mfilename('fullpath')), 'local', 'CBIS_DDSM');
if ~isfolder(root), mkdir(root); end
names = ["mass_case_description_train_set.csv", ...
    "mass_case_description_test_set.csv", ...
    "calc_case_description_train_set.csv", ...
    "calc_case_description_test_set.csv"];
times = ["1506796355038","1506796343175","1506796349666","1506796343686"];
for k = 1:numel(names)
    dest = fullfile(root,names(k));
    tmp = dest + ".tmp";
    urls = ["https://www.cancerimagingarchive.net/wp-content/uploads/" + names(k), ...
        "https://wiki.cancerimagingarchive.net/download/attachments/22516629/" + names(k) + ...
        "?api=v2&version=1&modificationDate=" + times(k)];
    ok = false;
    for url = urls
        try
            websave(tmp,url,weboptions('Timeout',60));
            T = readtable(tmp,'FileType','text','Delimiter',',','VariableNamingRule','preserve');
            assert(height(T)>0 && all(ismember(["patient_id","pathology","image file path"],string(T.Properties.VariableNames))), ...
                'Invalid CSV header or empty data.');
            movefile(tmp,dest,'f');
            ok = true; break
        catch ME
            if isfile(tmp), delete(tmp); end
            warning('%s',ME.message);
        end
    end
    if ~ok, error('Download %s manually from the official TCIA collection page.',names(k)); end
end
end
