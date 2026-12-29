"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import __future__
import ast
from pathlib import Path
from types import SimpleNamespace


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def extract(path, names, **env):
    tree = ast.parse(Path(path).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in names.split()]
    exec(compile(tree, path, 'exec', __future__.annotations.compiler_flag), env)
    return SimpleNamespace(**env)


def spec(mutant):
    import torch
    lib = extract('specdec.py', '_prob accept', torch=torch)
    p = lib._prob(torch.tensor([[2., 0.], [0., 2.]]), 0)
    gen = torch.Generator().manual_seed(31)
    token = int(mutant)
    result = lib.accept(p, p[token:token+1], [token], gen)
    # Identical distributions with an impossible proposal give zero residual mass.
    try:
        output = lib.accept(p, p[:1], [1], gen)
        handled = output == (0, 0)
    except RuntimeError as exc:
        if 'invalid multinomial distribution' not in str(exc):
            raise
        handled = False
    # A valid proposal from an FP32 softmax can hit the same boundary.
    # Control the draw directly so this check is independent of RNG versions.
    from unittest.mock import patch
    target = torch.tensor([[0.5, 0.5 - 2**-25], [1., 0.]])
    draft = torch.tensor([[0.5, 0.5]])
    with patch.object(torch, "rand", return_value=torch.tensor([1 - 2**-24])):
        stable = lib.accept(target, draft, [1], gen) == (1, 0)
    return dict(accepted_bonus=result == (1, 1), zero_mass_fallback=handled,
                rounded_proposal=stable)


result = spec(mutant)
print(json.dumps(result, allow_nan=False))
