#!/bin/bash
# One-time setup on the ICF LOGIN node (compute nodes run offline). PREREG_CT.md.
# Creates a separate environment so the existing 'pg' conda env is not changed.
set -eu
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"
echo "== disk before"; du -sh hf 2>/dev/null; quota -s 2>/dev/null || true
[ -d .ct_env ] || python -m venv --system-site-packages .ct_env
source .ct_env/bin/activate
pip install --upgrade "circuit-tracer" 2>&1 | tail -3
python -c "from importlib.metadata import version as v; print('circuit-tracer', v('circuit-tracer'), 'transformer-lens', v('transformer-lens'), 'transformers', v('transformers'), 'torch', v('torch'))"
python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download
import re
# transcoder config, then only the 26 transcoder files it names (about 7.9 GB)
cfg = hf_hub_download('mntss/gemma-scope-transcoders', 'config.yaml')
paths = re.findall(r'hf://google/gemma-scope-2b-pt-transcoders/(\S+?)"', open(cfg).read())
print(len(paths), 'transcoder files')
snapshot_download('google/gemma-scope-2b-pt-transcoders', allow_patterns=paths)
# the model itself (about 10.5 GB; needs the Gemma licence accepted on huggingface.co and a login on this machine)
snapshot_download('google/gemma-2-2b', allow_patterns=['*.json', '*.safetensors', 'tokenizer*'])
print('downloads done')
PY
echo "== disk after"; du -sh hf
