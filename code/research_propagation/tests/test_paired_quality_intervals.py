import numpy as np
import pytest
from research_propagation.paired_quality_intervals import paired_differences,bootstrap_binary_difference


def row(i, score):
    return dict(doc_id=i,doc_hash=str(i),prompt_hash='prompt',target_hash='target',acc=score)


def test_pairing_uses_document_identity_and_rejects_changed_prompts():
    a=[row(1,1),row(2,0)];b=[row(2,1),row(1,0)]
    np.testing.assert_array_equal(paired_differences(a,b,'acc'),[1,-1])
    b[0]['prompt_hash']='different'
    with pytest.raises(ValueError,match='prompt_hash'):
        paired_differences(a,b,'acc')


def test_identical_predictions_have_zero_paired_interval():
    values=bootstrap_binary_difference(np.zeros(100),np.random.default_rng(1),200)
    assert np.all(values==0)
    with pytest.raises(ValueError,match='duplicate'):
        paired_differences([row(1,1),row(1,0)],[row(1,1)],'acc')


@pytest.mark.parametrize('explicit_paths', [False, True])
def test_main_supports_default_and_explicit_paths(tmp_path, monkeypatch, explicit_paths):
    import json
    from research_propagation.paired_quality_intervals import main, METRICS
    argv=['paired_quality_intervals', '--repeats', '100', '--output', str(tmp_path/'out.json')]
    for side in ('left','right'):
        root=tmp_path/side
        samples=root/('custom_samples' if explicit_paths else 'samples')
        samples.mkdir(parents=True)
        ppl=root/('custom_ppl.json' if explicit_paths else 'wikitext2_ppl_full.json')
        argv.extend([f'--{side}', str(root)])
        if explicit_paths:
            argv.extend([f'--{side}-samples', str(samples), f'--{side}-ppl', str(ppl)])
        for task,metric in METRICS.items():
            item=row(1,1)
            item[metric]=1
            (samples/f'{task}.jsonl').write_text(json.dumps(item)+'\n')
        ppl.write_text(json.dumps({'dataset':'test', 'seqlen':2048,
            'segment_results':[{'segment':0,'tokens':2047,'input_sha256':'same','nll_sum':2047.0}]}))
    monkeypatch.setattr('sys.argv',argv)
    main()
    result=json.loads((tmp_path/'out.json').read_text())
    assert result['macro']['difference_pp']==0
    assert result['ppl']['ci95_nll']==[0,0]
    assert result['left_samples']==str(tmp_path/'left'/('custom_samples' if explicit_paths else 'samples'))
