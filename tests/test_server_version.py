"""A client learns the server's version when it connects."""

import pytest
from mcp import Client

import predictive_maintenance_mcp as package


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_the_handshake_reports_the_package_version(mode):
    async with Client(package.mcp, mode=mode) as client:
        assert client.server_info.version == package.__version__
