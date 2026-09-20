from os.path import dirname, basename, isfile, join
import glob
from importlib import import_module

modules = glob.glob(join(dirname(__file__), "*.py"))
__all__ = [
    basename(f)[:-3] for f in modules
    if isfile(f) and not f.endswith('__init__.py')
]

# Import all worker modules so their register_worker side effects are applied.
for _module in __all__:
    import_module(f"{__name__}.{_module}")
