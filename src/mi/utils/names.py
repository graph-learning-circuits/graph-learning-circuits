"""Convert method names into names that are safe in file paths."""


def safe_method_name(method: str, for_hpo: bool = False) -> str:
    """Replace spaces, plus signs, and hyphens in a method name with underscores.

    With ``for_hpo``, the function also lowercases the name and keeps hyphens.
    """
    if for_hpo:
        return method.lower().replace(" ", "_").replace("+", "_")
    return method.replace("-", "_").replace(" ", "_").replace("+", "_")
