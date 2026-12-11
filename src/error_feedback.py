"""Personal explanation of a wrong (or nearly right) answer, built from the answer itself and the learner's own history.

Two parts, both rule-based and offline:
  1. What exactly went wrong in the spelling: letters Spanish pronounces alike (b/v, ll/y, c/s/z, g/j),
     the silent h, ñ written as n, single r for rr, a missing / extra / swapped letter, a missing accent.
  2. What the learner's history says: how often this word was missed and in which mode, whether the
     other core mode is already fine, how long ago the word was last seen, and whether this kind of slip
     keeps coming back across words.
Every attempt stores its `error_kind` so later notes can count repeated patterns.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import unicodedata

# Letters (or letter groups) Spanish pronounces the same or nearly the same.
SOUND_ALIKE = [
    ({'b', 'v'}, 'b and v sound the same in Spanish'),
    ({'ll', 'y'}, 'll and y sound the same in most of the Spanish-speaking world'),
    ({'c', 's'}, 'c (before e/i), s and z often sound alike'),
    ({'z', 's'}, 'z and s sound alike in Latin America'),
    ({'c', 'z'}, 'c (before e/i) and z make the same sound'),
    ({'g', 'j'}, 'g (before e/i) and j make the same throaty sound'),
    ({'c', 'k'}, 'Spanish writes the k sound with c (or qu)'),
    ({'qu', 'k'}, 'Spanish writes the k sound with qu before e/i'),
]
MODE_NAMES = {'reverse_translate': 'Writing', 'listen': 'Listening', 'speak': 'Speaking', 'visual': 'Visual'}
PATTERN_LABELS = {
    'accent': 'a missing accent',
    'silent_h': 'the silent h',
    'enye': 'ñ written as n',
    'rr': 'single r for rr',
    'article': 'the wrong article (el/la)',
    'english': 'answering in English',
}


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize('NFKD', str(text or '').lower())
    return ''.join(ch for ch in nfkd if not unicodedata.combining(ch))


def _strip_article(text: str) -> str:
    toks = str(text or '').strip().lower().split()
    if len(toks) >= 2 and toks[0] in ('el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas'):
        toks = toks[1:]
    return ' '.join(toks).strip('.,!?;:"\'¡¿ ')


def spelling_difference(typed: str, target: str) -> dict | None:
    """The kind of spelling slip between a typed answer and the target, or None when they are unrelated.

    Returns {'kind', 'text'}; kinds: sound_alike:<a>/<b>, silent_h, enye, rr, accent, swap, missing, extra, letter.
    """
    t_raw, g_raw = _strip_article(typed), str(target).strip().lower()
    if not t_raw:
        return None
    if t_raw != g_raw and _fold(t_raw) == _fold(g_raw):
        if 'ñ' in g_raw and 'ñ' not in t_raw:
            return {'kind': 'enye', 'text': f'"ñ" is its own letter in Spanish: "{target}", not "{t_raw}".'}
        return {'kind': 'accent', 'text': f'Only the accent is missing: "{target}".'}
    t, g = _fold(t_raw), _fold(g_raw)
    if t == g:
        return None
    if len(t) == len(g):
        diff = [i for i in range(len(t)) if t[i] != g[i]]
        if len(diff) == 2 and diff[1] == diff[0] + 1 and t[diff[0]] == g[diff[1]] and t[diff[1]] == g[diff[0]]:
            return {'kind': 'swap', 'text': f'Two letters are swapped ("{t[diff[0]:diff[1] + 1]}" → '
                                            f'"{g[diff[0]:diff[1] + 1]}"): "{target}".'}
    sm = SequenceMatcher(None, t, g)
    if sm.ratio() < 0.6:
        return None
    ops = [op for op in sm.get_opcodes() if op[0] != 'equal']
    if len(ops) > 2:
        return None
    if g.startswith('h') and t == g[1:]:
        return {'kind': 'silent_h', 'text': f'The h is silent in Spanish but still written: "{target}".'}
    if 'rr' in g and t == g.replace('rr', 'r', 1):
        return {'kind': 'rr', 'text': f'This word has a rolled double rr: "{target}".'}
    if len(ops) == 1:
        tag, i1, i2, j1, j2 = ops[0]
        got, want = t[i1:i2], g[j1:j2]
        if tag == 'replace':
            for pair, why in SOUND_ALIKE:
                if {got, want} == pair:
                    return {'kind': f'sound_alike:{"/".join(sorted(pair))}',
                            'text': f'You wrote "{got}" where Spanish writes "{want}": {why}, so the spelling has to be remembered ("{target}").'}
            if len(got) == 2 and len(want) == 2 and got == want[::-1]:
                return {'kind': 'swap', 'text': f'Two letters are swapped ("{got}" → "{want}"): "{target}".'}
            return {'kind': 'letter', 'text': f'One spot is off: "{got}" should be "{want}" in "{target}".'}
        if tag == 'delete':
            return {'kind': 'extra', 'text': f'There is an extra "{got}": "{target}".'}
        if tag == 'insert':
            return {'kind': 'missing', 'text': f'A letter is missing ("{want}"): "{target}".'}
    if len(ops) == 2 and all(op[0] == 'replace' for op in ops):
        a, b = ops
        if t[a[1]:a[2]] == g[b[3]:b[4]] and t[b[1]:b[2]] == g[a[3]:a[4]]:
            return {'kind': 'swap', 'text': f'Two letters are swapped: "{target}".'}
    return {'kind': 'letter', 'text': f'Close, but a few letters differ: "{target}".'}


def error_kind_of(grade_kind: str, slip: dict | None) -> str | None:
    """One label per attempt for pattern counting (None for a clean correct answer)."""
    if slip:
        return slip['kind']
    return {
        'article_mismatch': 'article', 'english_answer': 'english', 'confused_word': 'confused',
        'accent_hint': 'accent', 'accent_meaning_mismatch': 'accent', 'dont_know': 'dont_know',
        'incorrect': 'unknown', 'close_typo': 'letter',
    }.get(grade_kind)


def personal_note(history: list[dict], word: dict, mode: str, error_kind: str | None, today: float,
                  missed_now: bool = True) -> list[str]:
    """Up to three short sentences about this learner and this word (history = attempts before this one).
    For an accepted answer (e.g. right but without the accent) only the cross-word pattern line is given."""
    wid = word['id']
    mine = [a for a in history if a.get('word_id') == wid and a.get('format') in MODE_NAMES] if missed_now else []
    notes: list[str] = []

    def missed(a):
        return not int(a.get('raw_correct', a.get('correct', 0)))

    in_mode = [a for a in mine if a['format'] == mode]
    misses_here = sum(1 for a in in_mode if missed(a))
    if misses_here:
        notes.append(f'This is miss number {misses_here + 1} for "{word["target_word"]}" in {MODE_NAMES.get(mode, mode)}.')
    other = 'listen' if mode == 'reverse_translate' else ('reverse_translate' if mode == 'listen' else None)
    if other:
        other_ok = [a for a in mine if a['format'] == other and not missed(a) and not a.get('after_intro')]
        if other_ok:
            if mode == 'listen':
                notes.append('You already write this word correctly, so the gap is in recognising it by ear: '
                             'replay the audio and match the sound to the spelling.')
            else:
                notes.append('You already recognise this word by ear, so the gap is in its spelling: '
                             'say it aloud slowly while typing.')
    if mine:
        gap = today - float(mine[-1].get('day', today))
        if gap >= 2.0:
            notes.append(f'You last saw it {gap:.0f} days ago; forgetting after a gap is normal and it will come back sooner now.')
    label = PATTERN_LABELS.get(error_kind or '') or (
        'letters that sound alike' if (error_kind or '').startswith('sound_alike') else None)
    if label:
        same = sum(1 for a in history if a.get('error_kind') == error_kind)
        if same >= 1:
            notes.append(f'Pattern: this is {same + 1} times now with {label} across your words.')
    return notes[:3]
