from execute import *
import json
root=Path('final')/name
if not (root/'T2_accepted.json').exists():
 bank=json.load(open(root/'conditional_bank.json'))
 assert bank
 (root/'T2_accepted.json').write_text(json.dumps(bank[:3],indent=2))
subprocess.run([sys.executable,'execute.py',name],check=True)
