"""Run the portal MCP server over stdio."""
import os
import sys

from rtseg_client import RTsegClient, parse_headers
from rtseg_mcp_server import Tools
from rtseg_mcp_server.protocol import serve


def main():
    try:
        client = RTsegClient(os.environ["RTSEG_URL"],
                             headers=parse_headers([os.getenv("RTSEG_CLIENT_HEADERS", "")]))
        tools = Tools(client, os.environ)
    except Exception:
        sys.stderr.write("Invalid portal or server configuration.\n")
        return 2
    serve(tools, sys.stdin.buffer, sys.stdout.buffer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
