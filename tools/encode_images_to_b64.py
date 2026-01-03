import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIS = ROOT / 'visualizations'
files = [
    'cholesky_agent_vs_slm.png',
    'agents_vs_slm_comparison.png',
]

for name in files:
    p = VIS / name
    out = VIS / (name + '.b64')
    if not p.exists():
        print(f'MISSING: {p}')
        continue
    data = p.read_bytes()
    b64 = base64.b64encode(data).decode('ascii')
    out.write_text(b64, encoding='ascii')
    print(f'WROTE: {out}')
