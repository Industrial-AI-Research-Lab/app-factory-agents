"""Routing hint towards create/edit, not a write boundary (docs/adr/0020).

A refused read costs the agent a turn; a missed write costs nothing that
``printf > f`` would not.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple, Union

Redirect = Tuple[Optional[str], str, str]
Token = Union[str, Redirect]

_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_STDOUT_OPS = {">", ">>", ">|", ">&"}
_BOTH_OPS = {"&>", "&>>"}
_WORD_END = set(" \t\n;&|<>()")


class _Unparsable(Exception):
    pass


def is_cat_file_write(command: str) -> bool:
    try:
        chains = _Scanner(command).chains()
    except _Unparsable:
        return bool(re.search(r"\bcat\b", command.lower())) and (
            ">" in command or "<<" in command
        )
    return any(_chain_writes(chain) for chain in chains)


def _chain_writes(segments: List[List[Token]]) -> bool:
    cat_seen = False
    for segment in segments:
        argv = [t for t in segment if isinstance(t, str) and t]
        while argv and _ASSIGNMENT.match(argv[0]):
            argv.pop(0)
        cat_seen = cat_seen or (bool(argv) and argv[0] == "cat")
        if not cat_seen:
            continue
        if any(_redirect_writes_file(t) for t in segment if isinstance(t, tuple)):
            return True
        if (
            argv
            and argv[0] == "tee"
            and any(_is_file(a) for a in argv[1:] if not a.startswith("-"))
        ):
            return True
    return False


def _redirect_writes_file(redirect: Redirect) -> bool:
    fd, op, target = redirect
    if op in _BOTH_OPS:
        return _is_file(target)
    if op not in _STDOUT_OPS or fd not in (None, "1"):
        return False
    if op == ">&" and (target.isdigit() or target == "-"):
        return False
    return _is_file(target)


def _is_file(target: str) -> bool:
    return bool(target) and not target.startswith("/dev/")


class _Scanner:
    def __init__(self, text: str):
        self.s = text
        self.i = 0
        self.heredocs: List[Tuple[str, bool]] = []

    def chains(self) -> List[List[List[Token]]]:
        chains: List[List[List[Token]]] = []
        segments: List[List[Token]] = []
        segment: List[Token] = []

        def close_chain() -> None:
            nonlocal segments, segment
            segments.append(segment)
            chains.append(segments)
            segments, segment = [], []

        s = self.s
        while self.i < len(s):
            c = s[self.i]
            two = s[self.i : self.i + 2]
            if c in " \t":
                self.i += 1
            elif two == "\\\n":
                # Token-boundary line join: otherwise `\` then `# … > …` enters _word.
                self.i += 2
            elif c == "#":
                # Otherwise `cat f # x > y` looks like a write: bash comments out to EOL.
                end = s.find("\n", self.i)
                self.i = end if end >= 0 else len(s)
            elif c == "\n":
                self.i += 1
                self._skip_heredoc_bodies()
                close_chain()
            elif two in ("&&", "||") or c == ";":
                self.i += 2 if two in ("&&", "||") else 1
                close_chain()
            elif two == "|&" or c == "|":
                self.i += 2 if two == "|&" else 1
                segments.append(segment)
                segment = []
            elif two == "&>":
                segment.append(self._redirect(None))
            elif c == "&":
                self.i += 1
                close_chain()
            elif c in "<>":
                segment.append(self._redirect(None))
            elif c in "()":
                self.i += 1
                segment.append(c)
            else:
                word, quoted = self._word()
                if (
                    word.isdigit()
                    and not quoted
                    and self.i < len(s)
                    and s[self.i] in "<>"
                ):
                    segment.append(self._redirect(word))
                else:
                    segment.append(word)
        if self.heredocs:
            raise _Unparsable
        close_chain()
        return chains

    def _redirect(self, fd: Optional[str]) -> Redirect:
        s = self.s
        for op in (
            "&>>",
            "&>",
            "<<<",
            "<<-",
            "<<",
            ">>",
            ">|",
            ">&",
            "<&",
            "<>",
            ">",
            "<",
        ):
            if s.startswith(op, self.i):
                self.i += len(op)
                break
        while self.i < len(s) and s[self.i] in " \t":
            self.i += 1
        target, _ = self._word()
        if op in ("<<", "<<-"):
            if not target:
                raise _Unparsable
            self.heredocs.append((target, op == "<<-"))
        return (fd, op, target)

    def _word(self) -> Tuple[str, bool]:
        s, out, quoted = self.s, [], False
        while self.i < len(s) and s[self.i] not in _WORD_END:
            c = s[self.i]
            if c == "\\":
                if s[self.i + 1 : self.i + 2] != "\n":
                    out.append(s[self.i + 1 : self.i + 2])
                self.i += 2
            elif c == "'":
                end = s.find("'", self.i + 1)
                if end < 0:
                    raise _Unparsable
                out.append(s[self.i + 1 : end])
                self.i, quoted = end + 1, True
            elif c == '"':
                out.append(self._double_quoted())
                quoted = True
            elif c == "`":
                end = s.find("`", self.i + 1)
                if end < 0:
                    raise _Unparsable
                out.append(s[self.i : end + 1])
                self.i = end + 1
            elif s.startswith("$(", self.i):
                out.append(self._balanced_parens())
            else:
                out.append(c)
                self.i += 1
        return "".join(out), quoted

    def _double_quoted(self) -> str:
        s, out = self.s, []
        self.i += 1
        while self.i < len(s):
            c = s[self.i]
            if c == '"':
                self.i += 1
                return "".join(out)
            if c == "\\":
                out.append(s[self.i : self.i + 2])
                self.i += 2
            elif s.startswith("$(", self.i):
                out.append(self._balanced_parens())
            else:
                out.append(c)
                self.i += 1
        raise _Unparsable

    def _balanced_parens(self) -> str:
        s, start, depth = self.s, self.i, 0
        self.i += 1
        while self.i < len(s):
            c = s[self.i]
            if c == "\\":
                self.i += 2
                continue
            if c in "'\"`":
                end = s.find(c, self.i + 1)
                if end < 0:
                    raise _Unparsable
                self.i = end + 1
                continue
            depth += {"(": 1, ")": -1}.get(c, 0)
            self.i += 1
            if depth == 0:
                return s[start : self.i]
        raise _Unparsable

    def _skip_heredoc_bodies(self) -> None:
        s = self.s
        for marker, strip_tabs in self.heredocs:
            while True:
                if self.i >= len(s):
                    raise _Unparsable
                end = s.find("\n", self.i)
                line = s[self.i : end if end >= 0 else len(s)]
                self.i = end + 1 if end >= 0 else len(s)
                if (line.lstrip("\t") if strip_tabs else line) == marker:
                    break
        self.heredocs = []
