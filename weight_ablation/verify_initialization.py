"""Check that identical seeds rebuild the exact full Aurora state on CPU."""
import gc
import hashlib
import json
from pathlib import Path
from run import ROOT,HERE,seed_all
from aurora.configuration_aurora import AuroraConfig
from aurora.modeling_aurora import AuroraForPrediction

digests=[]
for _ in range(2):
    seed_all(5252)
    cfg=AuroraConfig.from_json_file(str(ROOT/'teamC_aurora/aurora/config.json'))
    model=AuroraForPrediction(cfg)
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        h.update(name.encode()); h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    digests.append(h.hexdigest())
    del model
    gc.collect()
assert digests[0]==digests[1],digests
registered=HERE/'results/initial_seed5252.json'
if registered.exists():
    assert json.loads(registered.read_text())['sha256']==digests[0]
result={'identical_initialization':True,'seed':5252,'sha256':digests[0],
        'matches_registered_run':registered.exists()}
(HERE/'initialization_verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
