"""Fetch at most8short licensed FLEURS utterances after separate speech approval.

No Quantum clips, training or uploads. Source data stays under ignored development
storage. Published validation is used only as our small development diagnostic.
"""
import argparse,hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved-speech-download',action='store_true',required=True)
    args=parser.parse_args()
    folder=ROOT/'data/local_development/fleurs_diagnostic';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'manifest.json').exists():raise RuntimeError('Preserve the existing frozen diagnostic; do not silently reselect its clips')
    records=[];total=0
    for config,language in (('sw_ke','sw'),('en_us','en')):
        url=f'https://datasets-server.huggingface.co/first-rows?dataset=google/fleurs&config={config}&split=validation'
        with urllib.request.urlopen(url,timeout=30) as response:metadata=json.load(response)
        candidates=[item['row'] for item in metadata['rows'] if item['row'].get('transcription') and 4<=item['row'].get('num_samples',0)/16000<=10]
        if len(candidates)<4:raise RuntimeError('Not enough short published transcript/audio pairs; no broader dataset download')
        for i,row in enumerate(candidates[:4]):
            audio=row['audio'][0]['src'];target=folder/f"{config}_{row['id']}.wav"
            if '/--/70bb2e84b976b7e960aa89f1c648e09c59f894dd/--/' not in audio:
                raise RuntimeError('Publisher data revision changed; review and pin before downloading a new diagnostic')
            with urllib.request.urlopen(urllib.request.Request(audio,method='HEAD'),timeout=30) as response:size=int(response.headers['Content-Length'])
            if size>2000000 or total+size>10000000:raise RuntimeError('Separate approved10MBspeech budget exceeded')
            with urllib.request.urlopen(audio,timeout=30) as response:data=response.read(size+1)
            if len(data)!=size:raise RuntimeError('Audio transfer size mismatch')
            target.write_bytes(data);total+=len(data)
            records.append({'id':str(row['id']),'config':config,'language':language,'split':'tune' if i<2 else 'heldout',
                            'path':target.name,'reference':row['transcription'],'raw_reference':row.get('raw_transcription'),
                            'source_url':audio.split('?')[0],'source_split':'FLEURSvalidation','sha256':hashlib.sha256(data).hexdigest(),
                            'bytes':len(data),'num_samples_publisher':row['num_samples']})
    manifest={'dataset':'google/fleurs','revision':'70bb2e84b976b7e960aa89f1c648e09c59f894dd','license':'CC-BY-4.0',
              'attribution':'Google FLEURS, Conneau etal.,2022; publisher HFdatasetcard','role':'development','approved_for_optimization':True,
              'scope':'Eight short read-speech utterances; not representative telephone/business/mixed-language or official acceptance',
              'selection':'First4perlanguage with published4..10s length and transcript, before recognition; no result-based filtering',
              'split_definition':'First2perlanguage tune, next2heldout, frozen before enhancement/ASR. Speaker identity unavailable; no speaker-disjoint claim',
              'official_quantum_audio':False,'download_bytes':total,'records':records}
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    public={k:v for k,v in manifest.items() if k!='records'};public['records']=[{k:v for k,v in r.items() if k not in ('reference','raw_reference')} for r in records]
    (ROOT/'reports/model_optimization/fleurs_provenance.json').write_text(json.dumps(public,indent=2),encoding='utf-8')
    print(json.dumps({'clips':len(records),'bytes':total,'manifest':str(folder/'manifest.json'),'official_data':False}))


if __name__=='__main__':main()
