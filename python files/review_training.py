"""Read the learning curve, never modify a checkpoint or training labels."""
from pathlib import Path
import sys
import torch

def review(checkpoint):
    checkpoint=Path(checkpoint).resolve()
    sys.path.insert(0,str(checkpoint.parents[1]))
    import local_review
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model,text=local_review.review_training(state['test_metrics'])
    output=checkpoint.with_suffix('.training-review.txt')
    output.write_text('Advisory review | '+model+'\nTraining and validation only\n\n'+text+'\n',encoding='utf8')
    return output

if __name__=='__main__':
    try:
        print(review(Path(__file__).resolve().parents[1]/'processed Dataset/computer_vision_model.pth'))
    except Exception as exc:
        raise SystemExit('Training review unavailable: '+str(exc))
