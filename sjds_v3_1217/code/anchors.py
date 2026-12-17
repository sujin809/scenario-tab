from pairs import *
g=context()
root=Path('final')/name
def anchors():
 found={}
 for path in sorted(root.glob('graph?.response.json')):
  ch=json.load(open(path))['choices'][0]
  if ch['finish_reason']!='stop':continue
  for idx,ids in enumerate(json.loads(ch['message']['content'])['triples']):
   for a,b in it.combinations(sorted(ids),2):
    if a in g and b in g[a][2]:
     found.setdefault((a,b),[path.name,idx])
 return found
if __name__=='__main__':
 found=anchors()
 print(len(found),sum(1 for a,b in found for c in g[a][2].keys()&g[b][2].keys() if not (arr[a]*arr[b]*arr[c]).any()))
