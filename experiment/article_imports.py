"""Import-by-path helpers for the read-only article repository.

The article code (``src/ctw.py`` alignment chain, ``src/correlations.py``
Pearson helper) is imported from its original location — never copied,
never modified. Loading by file location keeps the article's ``src``
package off ``sys.path``, which avoids the package-name clash with this
project's own ``src`` package.
"""

import importlib.util

try:
    from .paths import ARTICLE_SRC_DIR
except ImportError:  # executed as a script from inside src/
    from paths import ARTICLE_SRC_DIR

_CACHE = {}


def _load_article_module(filename):
    """
    Load one module file of the article repository (cached).

    Args:
        filename (str): Module file name, e.g. ``"ctw.py"``.

    Returns:
        module: The imported module object.
    """
    if filename not in _CACHE:
        path = ARTICLE_SRC_DIR / filename
        spec = importlib.util.spec_from_file_location(
            f"article_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CACHE[filename] = module
    return _CACHE[filename]


def article_ctw():
    """
    Access the article CTW chain.

    Returns:
        module: ``src/ctw.py`` of the article repository, providing
        ``apply_ctw_path`` and ``zero_phase_lowpass_filter``.
    """
    return _load_article_module("ctw.py")


def article_correlations():
    """
    Access the article per-channel Pearson helper.

    Returns:
        module: ``src/correlations.py`` of the article repository,
        providing ``compute_correlation_simple``.
    """
    return _load_article_module("correlations.py")


def article_stats():
    """
    Access the article paired-t-test machinery.

    Returns:
        module: ``src/stats_tests.py`` of the article repository,
        providing ``paired_ttests_holm`` (paired t-tests with Holm
        correction, family-wise error rate controlled at 0.05).
    """
    return _load_article_module("stats_tests.py")
