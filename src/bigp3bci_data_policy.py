"""Test-set policy: every analysis reads Train EDFs only, except the one final Test evaluation.

bigP3BCI stores recordings as <study>/<subject>/<session>/<split>/<condition>/<file>.edf.
The Test split holds the Static, Dyn and DynBigram conditions. Scripts call
``require_train_edf`` before opening an EDF or trusting a cached processing record.

The single exception is ``scripts/run_test_evaluation.py`` (docs/test_evaluation_plan.md). It may
read SE003 Test/Static and Test/Dyn only, through ``test_edf_paths`` and ``require_test_edf``,
and only with an explicit confirmation flag. DynBigram, other sessions and Train paths are refused.

A second, post hoc reader was added on 2026-12-10 after that run (docs/test_history_amount_plan.md):
``scripts/run_test_history_amount.py`` reads only the SE003 static epochs the final evaluation saved,
checks them with ``require_test_record`` and the same confirmation flag, and opens no Test EDF.
"""
from pathlib import Path

TRAIN_SPLIT='Train'
FORBIDDEN_PARTS=frozenset({'Test','Static','Dyn','DynBigram'})

# Final Test evaluation only (docs/test_evaluation_plan.md). Keys are the code-side names.
TEST_SPLIT='Test'
TEST_CONDITIONS={'static':'Static','dyn':'Dyn'}
TEST_SESSIONS=frozenset({'SE003'})
TEST_EVALUATION_SCRIPT='scripts/run_test_evaluation.py'
TEST_HISTORY_AMOUNT_SCRIPT='scripts/run_test_history_amount.py'
TEST_READER_SCRIPTS=frozenset({TEST_EVALUATION_SCRIPT,TEST_HISTORY_AMOUNT_SCRIPT})


def require_train_edf(path):
    """Return ``path`` as a Path if it is a Train EDF; raise ValueError otherwise."""
    path=Path(path)
    forbidden=FORBIDDEN_PARTS.intersection(path.parts)
    if forbidden:
        raise ValueError(f'Test-set policy: {sorted(forbidden)} data are not read ({path.name})')
    if len(path.parts)<3 or path.parts[-3]!=TRAIN_SPLIT:
        raise ValueError(f'Test-set policy: expected <session>/Train/<condition>/<file> ({path})')
    return path


def require_train_record(record):
    """Check the ``source_edf`` of a cached preprocessing record."""
    return require_train_edf(record['source_edf'])


def _confirmed(confirm):
    if confirm is not True:
        raise PermissionError('Test-set policy: Test data are read only by the final evaluation '
                              f'({TEST_EVALUATION_SCRIPT}) with --confirm-test-read')


def require_test_edf(path,condition,confirm=False):
    """Return ``path`` if it is an allowed final-evaluation Test EDF of ``condition`` ('static' or 'dyn')."""
    _confirmed(confirm)
    if condition not in TEST_CONDITIONS:
        raise ValueError(f'Test-set policy: condition {condition!r} is not part of the final evaluation')
    path=Path(path)
    if len(path.parts)<5:
        raise ValueError(f'Test-set policy: expected <subject>/<session>/Test/<condition>/<file> ({path})')
    session,split,folder=path.parts[-4],path.parts[-3],path.parts[-2]
    if split!=TEST_SPLIT or folder!=TEST_CONDITIONS[condition]:
        raise ValueError(f'Test-set policy: not a {TEST_CONDITIONS[condition]} Test EDF ({path})')
    if session not in TEST_SESSIONS:
        raise ValueError(f'Test-set policy: session {session} is not part of the final evaluation ({path})')
    if path.suffix.lower()!='.edf':
        raise ValueError(f'Test-set policy: not an EDF ({path})')
    return path


def require_test_record(record,condition,confirm=False):
    """Check the ``source_edf`` of a final-evaluation preprocessing record."""
    return require_test_edf(record['source_edf'],condition,confirm)


def test_edf_paths(study_root,subject,session,condition,confirm=False):
    """Sorted EDFs of one subject's allowed Test condition; nothing else is listed."""
    _confirmed(confirm)
    if session not in TEST_SESSIONS or condition not in TEST_CONDITIONS:
        raise ValueError(f'Test-set policy: {session}/{condition} is not part of the final evaluation')
    folder=Path(study_root)/subject/session/TEST_SPLIT/TEST_CONDITIONS[condition]
    return [require_test_edf(p,condition,confirm) for p in sorted(folder.glob('*.edf'))]
