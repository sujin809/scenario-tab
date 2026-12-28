from candidates import *

def records():
    for key in keys():
        file=TOP/'plans'/f'{key}.json'
        if not file.exists():continue
        record=json.loads(file.read_text())
        p=record['proposal']
        evidence=json.loads(json.loads((WORK/'profiles'/file.name).read_text())['messages'][1]['content'])
        yield key,record,p,evidence

if __name__=='__main__':
    for key,r,p,e in records():
        desc=lambda a: a['pair']+' '+a['both']
        first='first' if p['selected']=='first' else 'alternative'
        second='alternative' if first=='first' else 'first'
        print(key,desc(p[first]),' / ',desc(p[second]))
