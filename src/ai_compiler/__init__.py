"""AI Pre-Flight Data Compiler: an MCP server that cleans and profiles data before it reaches an LLM."""

import logging
import sys


def main() -> None:
    # stdout carries the MCP stdio protocol; all logging goes to stderr.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from ai_compiler.server import run

    run()
