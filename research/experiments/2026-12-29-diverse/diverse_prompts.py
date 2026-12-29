"""Training summaries only. No assignment of a hidden group or observed triples in prompts."""
import json
import os
from pathlib import Path
from discover import h

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['EXTEND'])
NAMES=['Credit','Adult','Shoppers']
PROMPT="""Propose NPLAN substantively distinct real-world mechanisms that could produce overlooked subpopulations. Write short Korean text. Do not name a missing group. You see aggregates only, with no targets. Adult is cross-sectional; Credit covers April-August, and markers can occur in any month; Shoppers is one visit. For each mechanism choose one exact marker key as an anchor. Use as many distinct anchors as possible and cover different kinds of activities. Do not propose additional mandatory conditions. Never equate a device or month with a motive. Avoid implications based on protected characteristics. Give a concrete operational decision affected, a predicted shift in one listed association (risk difference in percentage points relative to this table), and an independently testable shift in an extra event. Explain the reasoning in one short sentence. Choose a relation on separate columns from the anchor, e.g. do not use education as both anchor and association. Each direction refers to the signed difference, not its absolute value. Vary the association, extra and directions when appropriate. Constrain claims to hypotheses. Values after labels are percentages."""

def packet(n,g):
    profile=h.profile(n,h.train(n,g))
    profile['markers'].pop('unreported',None)
    count=min(9,len(profile['markers']))
    extra=h.instruments(n)[2]
    fields=dict(situation=h.S,stakes=h.S,anchor=h.enum(profile['markers']),
                relation=h.enum(profile['association_points']),direction=h.enum(['higher','lower']),
                extra=h.enum(extra),prediction=h.enum(['higher','lower']),reason=h.S)
    packet=h.payload(PROMPT.replace('NPLAN',str(count)),profile,fields,'propose',3150)
    schema=packet['response_format']['json_schema']['schema']['properties']['plans']
    schema.update(minItems=count,maxItems=count)
    packet['temperature']=.7
    return json.dumps(packet,ensure_ascii=False,separators=(',',':')).encode()


if __name__=='__main__':
    for n in NAMES:
        for g in range(5):
            data=packet(n,g)
            print(n,g,len(data))
            assert len(data)<9000
            (ROOT/f'{n}_{g}.prompt').write_bytes(data)
