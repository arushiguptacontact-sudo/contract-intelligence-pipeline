from __future__ import annotations

from contractiq.parsing.base import ParsedDoc, Parser, cached_parse


def get_parser(name: str) -> Parser:
    if name == "pypdf":
        from contractiq.parsing.pypdf_parser import PypdfParser
        return PypdfParser()
    if name == "docling":
        from contractiq.parsing.docling_parser import DoclingParser
        return DoclingParser()
    if name == "llamaparse":
        from contractiq.parsing.llamaparse_parser import LlamaParseParser
        return LlamaParseParser()
    if name == "multimodal":
        from contractiq.parsing.multimodal import MultimodalParser
        return MultimodalParser()
    raise ValueError(f"unknown parser {name!r}")


PARSERS = ["pypdf", "docling", "llamaparse", "multimodal"]
__all__ = ["ParsedDoc", "Parser", "cached_parse", "get_parser", "PARSERS"]
