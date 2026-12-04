"""Strict acceptance gates; ordinary corpus WER is never replaced with capped WER."""
import math
from decimal import Decimal


def recognition_metrics(rows):
    """Aggregate supplier evaluator counts; preserve insertions and corpus weighting."""
    def total(key):
        values = [r.get(key, 0) for r in rows]
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in values):
            raise ValueError('Metric counts must be nonnegative integers')
        return sum(values)
    words, chars, details = total('ref_words'), total('ref_chars'), total('kw_total')
    hits = total('kw_hit')
    if hits > details:
        raise ValueError('Detail hits exceed reference details')
    return {'wer_pct': 100*total('word_err')/words if words else None,
            'cer_pct': 100*total('char_err')/chars if chars else None,
            'keyword_acc_pct': 100*hits/details if details else None,
            'reference_words': words, 'reference_chars': chars, 'reference_details': details}


def assess(candidate, raw):
    """Missing evidence is pending; no partial profile becomes fully accepted."""
    gates = {}
    def gate(name, value, predicate, target):
        available = value is not None and not (isinstance(value, (float, int)) and not math.isfinite(value))
        gates[name] = {'value': value, 'target': target,
                       'status': ('pass' if predicate(value) else 'fail') if available else 'pending'}
    rw, cw = raw.get('wer_pct'), candidate.get('wer_pct')
    # Decimal input percentages keep the exact20% boundary from failing through
    # binary subtraction (74.6 ->59.68). No acceptance tolerance is introduced.
    reduction = float(100*(Decimal(str(rw))-Decimal(str(cw)))/Decimal(str(rw))) if rw is not None and cw is not None and rw > 0 else None
    gate('relative_wer_reduction_pct', reduction, lambda x: x >= 20, '>=20% on the same held-out development population')
    rc, cc = raw.get('clean_wer_pct'), candidate.get('clean_wer_pct')
    gate('clean_wer_delta_pp', cc-rc if cc is not None and rc is not None else None, lambda x:x <= 1, '<=1pp')
    rd, cd = raw.get('keyword_acc_pct'), candidate.get('keyword_acc_pct')
    gate('detail_gain_pp', cd-rd if cd is not None and rd is not None else None, lambda x:x >= 15, '>=15pp')
    gate('causal_max_ms', candidate.get('causal_max_ms'), lambda x:0 <= x < 30, 'strictly<30ms capture-to-output, actual paced and controlled maxima')
    gate('single_core_throughput_x', candidate.get('single_core_throughput_x'), lambda x:x >= 5, '>=5x verified one-core')
    for name in ('actual_neural_inference_verified','annotated_business_details_verified','genuine_streaming','one_core_verified','offline_verified','cpu_only_verified',
                 'telephone_format_verified','exact_duration_verified','speech_review_passed',
                 'model_rights_cleared','representative_heldout_verified'):
        gate(name, candidate.get(name), lambda x:x is True, 'verified true')
    gate('languages', candidate.get('languages_verified'), lambda x:set(x) >= {'sw','en','mixed'}, 'Swahili, English and mixed speech evaluated')
    states = [g['status'] for g in gates.values()]
    return {'accepted': all(s == 'pass' for s in states),
            'status': 'accepted' if all(s == 'pass' for s in states) else ('rejected' if 'fail' in states else 'pending'),
            'gates': gates, 'wer_definition': 'Uncapped ordinary corpus WER: total substitutions+deletions+insertions / total reference words',
            'scope': 'Development evidence only; official Quantum acceptance remains separate'}
