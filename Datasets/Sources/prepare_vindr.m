function prepare_vindr()
% Build local task annotation CSVs from a personally authorized VinDr copy.
root = fileparts(fileparts(mfilename('fullpath')));
source = fullfile(root,'Sources','local','VinDr_Mammo');
B = readtable(fullfile(source,'breast-level_annotations.csv'),'TextType','string');
F = readtable(fullfile(source,'finding_annotations.csv'),'TextType','string');
assert(all(ismember(["study_id","image_id","laterality","view_position","split","breast_density","breast_birads"],string(B.Properties.VariableNames))), 'Unexpected breast CSV schema.');
assert(all(ismember(["study_id","image_id","finding_categories","xmin","ymin","xmax","ymax","split"],string(F.Properties.VariableNames))), 'Unexpected finding CSV schema.');
B.image_path = fullfile(string(source),'images',B.study_id,B.image_id + ".dicom");
F.image_path = fullfile(string(source),'images',F.study_id,F.image_id + ".dicom");
saveTask(root,'Preprocessing',B);
saveTask(root,'Density',B);
saveTask(root,'Multi_View',B);
saveTask(root,'BI_RADS',B);
% Keep all rows: target=false is NOT proof of no lesion. Group by image for detection.
M = F; M.target = contains(fillmissing(F.finding_categories,'constant',""),'"Mass"') | contains(fillmissing(F.finding_categories,'constant',""),"'Mass'");
C = F; C.target = contains(fillmissing(F.finding_categories,'constant',""),'"Suspicious Calcification"') | contains(fillmissing(F.finding_categories,'constant',""),"'Suspicious Calcification'") | contains(fillmissing(F.finding_categories,'constant',""),'"Calcification"') | contains(fillmissing(F.finding_categories,'constant',""),"'Calcification'");
assert(any(M.target) && any(C.target),'Check raw finding category spelling before proceeding.');
saveTask(root,'Mass',M); saveTask(root,'Calcification',C);
end
function saveTask(root,name,T)
folder = fullfile(root,name,'local');
if ~isfolder(folder), mkdir(folder); end
writetable(T,fullfile(folder,'annotations.csv'));
end
