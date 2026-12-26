# Deployment Guide: Enterprise HTTPS

Deploy the Predictive Maintenance MCP Server as an **HTTPS endpoint** for remote Claude Desktop instances or any MCP client that requires a network-accessible server. For Microsoft Copilot Studio, which supports the streamable HTTP transport but no longer SSE, see [Connecting Microsoft Copilot Studio](#connecting-microsoft-copilot-studio-step-by-step).

> **No Docker?** No problem. Options A and B below work with just Python + a reverse proxy — no containers required.

> **Signal files:** network clients cannot read them until the operator opts in. See [Signal Files over a Network Connection](#signal-files-over-a-network-connection).

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Option A — Direct Python + Reverse Proxy (No Docker)](#option-a--direct-python--reverse-proxy-no-docker)
3. [Option B — Windows Service (Corporate IT)](#option-b--windows-service-corporate-it)
4. [Option C — Docker Compose + Caddy](#option-c--docker-compose--caddy)
5. [Option D — Azure App Service (Cloud)](#option-d--azure-app-service-cloud)
6. [Connecting Microsoft Copilot Studio (Step-by-Step)](#connecting-microsoft-copilot-studio-step-by-step)
7. [Connecting Other MCP Clients](#connecting-other-mcp-clients)
8. [Authentication](#authentication)
9. [Security Considerations](#security-considerations)
10. [Signal Files over a Network Connection](#signal-files-over-a-network-connection)
11. [CLI Reference](#cli-reference)
12. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
┌──────────────────────┐
│  MCP Client          │
│  (Copilot Studio,    │   HTTPS (port 443)
│   Claude Desktop,    │ ──────────────────► ┌─────────────────┐
│   VS Code, etc.)     │                     │  Reverse Proxy   │
└──────────────────────┘                     │  (Caddy / nginx / │
                                             │   IIS / Azure)    │
                                             └────────┬────────┘
                                                      │ HTTP :8000
                                             ┌────────▼────────┐
                                             │  MCP Server      │
                                             │  (SSE transport)  │
                                             └─────────────────┘
```

| Transport | Protocol | Use case |
|-----------|----------|----------|
| `stdio` (default) | Standard I/O | Local: Claude Desktop, VS Code |
| `sse` | HTTP + Server-Sent Events | **Remote: networked clients** |
| `streamable-http` | HTTP (MCP 2025-03-26 spec) | Remote: newer MCP clients, including Microsoft Copilot Studio |

---

## Option A — Direct Python + Reverse Proxy (No Docker)

**Best for**: Corporate environments where Docker is not available.

### 1. Install the server

```bash
# On the server machine
pip install predictive-maintenance-mcp[sse]

# Or from source
git clone https://github.com/LGDiMaggio/predictive-maintenance-mcp.git
cd predictive-maintenance-mcp
pip install -e .[sse]
```

### 2. Start the SSE server

```bash
# Linux / macOS
predictive-maintenance-mcp --transport sse --host 127.0.0.1 --port 8000

# Windows (PowerShell)
predictive-maintenance-mcp --transport sse --host 127.0.0.1 --port 8000

# Or with environment variables
set MCP_TRANSPORT=sse
set MCP_HOST=127.0.0.1
set MCP_PORT=8000
predictive-maintenance-mcp
```

**Verify** the server is running:

```bash
curl http://127.0.0.1:8000/sse
# Should return an SSE event stream (text/event-stream)
```

### 3. Add a reverse proxy for HTTPS

You need a reverse proxy to terminate TLS (HTTPS). Choose one:

> **What the proxy must send to a server bound to `127.0.0.1`:** a loopback `Host` with its port, such as `127.0.0.1:8000`, or the server answers `421 Invalid Host header`; and `X-Forwarded-For` or `Forwarded`. Without that header, calls through the proxy count as direct local calls, with no error (see [Signal Files over a Network Connection](#signal-files-over-a-network-connection)). The Caddy and nginx examples below send both.

#### Option A1: Caddy (simplest — auto TLS)

Install Caddy: https://caddyserver.com/docs/install

Create a `Caddyfile`:

```
mcp.yourdomain.com {
    reverse_proxy 127.0.0.1:8000 {
        header_up Host {upstream_hostport}
    }
}
```

Run Caddy:

```bash
caddy run
```

Caddy automatically obtains Let's Encrypt TLS certificates. Your server is now at `https://mcp.yourdomain.com/sse`.

#### Option A2: nginx

```nginx
server {
    listen 443 ssl;
    server_name mcp.yourdomain.com;

    ssl_certificate     /etc/ssl/certs/your-cert.pem;
    ssl_certificate_key /etc/ssl/private/your-key.pem;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;

        # Required for SSE (Server-Sent Events)
        proxy_set_header Connection '';
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding off;

        proxy_set_header Host $proxy_host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # SSE connections stay open
        proxy_read_timeout 86400s;
        proxy_send_timeout 86400s;
    }
}
```

#### Option A3: IIS with URL Rewrite + ARR (Windows Server)

For Windows Server environments with IIS:

1. Install **URL Rewrite** and **Application Request Routing (ARR)** from the IIS module gallery
2. Enable ARR proxy: IIS Manager → Server → Application Request Routing → Server Proxy Settings → Enable proxy
3. Add a reverse proxy rule in `web.config`:

```xml
<configuration>
  <system.webServer>
    <rewrite>
      <rules>
        <rule name="MCP Reverse Proxy" stopProcessing="true">
          <match url="(.*)" />
          <action type="Rewrite" url="http://127.0.0.1:8000/{R:1}" />
        </rule>
      </rules>
    </rewrite>
    <!-- Disable response buffering for SSE -->
    <httpProtocol>
      <customHeaders>
        <add name="X-Content-Type-Options" value="nosniff" />
      </customHeaders>
    </httpProtocol>
  </system.webServer>
</configuration>
```

4. Bind HTTPS to your site with your corporate TLS certificate.

> **Important for IIS**: Disable response buffering and set `responseBufferLimit="0"` on the handler to allow SSE streaming.

> **Check this example before relying on it.** It has not been tested with the restriction on signal files. ARR must send `X-Forwarded-For`; without it, calls through IIS count as direct local calls, with no error. From another machine, `load_signal` with an absolute path must be refused.

---

## Option B — Windows Service (Corporate IT)

Run the server as a persistent Windows service using [NSSM](https://nssm.cc/) (Non-Sucking Service Manager):

```powershell
# 1. Install NSSM (or use winget)
winget install nssm

# 2. Install the service
nssm install PredictiveMaintenanceMCP "C:\path\to\.venv\Scripts\predictive-maintenance-mcp.exe"
nssm set PredictiveMaintenanceMCP AppParameters "--transport sse --host 127.0.0.1 --port 8000"
nssm set PredictiveMaintenanceMCP AppDirectory "C:\path\to\predictive-maintenance-mcp"
nssm set PredictiveMaintenanceMCP DisplayName "Predictive Maintenance MCP Server"
nssm set PredictiveMaintenanceMCP Description "MCP server for industrial machinery diagnostics"
nssm set PredictiveMaintenanceMCP Start SERVICE_AUTO_START

# 3. Start the service
nssm start PredictiveMaintenanceMCP
```

Then configure IIS, Caddy, or nginx as the reverse proxy (see Option A above).

---

## Option C — Docker Compose + Caddy

> **Requires** Docker and Docker Compose. Skip this if Docker is not available in your environment.

### Prerequisites

- Docker and Docker Compose installed
- A domain name pointing to your server (e.g. `mcp.example.com`)
- Ports 80 and 443 open on the firewall

### Steps

1. **Clone the repository** on your server:

   ```bash
   git clone https://github.com/LGDiMaggio/predictive-maintenance-mcp.git
   cd predictive-maintenance-mcp
   ```

2. **Edit the Caddyfile**: replace `mcp.example.com` with your domain, and add authentication as [Authentication](#authentication) describes, keeping `mcp-server:8000` as the upstream. The Caddyfile as shown forwards every request:

   ```
   mcp.yourdomain.com {
       reverse_proxy mcp-server:8000
   }
   ```

3. **Uncomment the Caddy service** in `docker-compose.yml` and remove the `ports` entry `"127.0.0.1:8000:8000"` from `mcp-server`. Caddy reaches the server over the compose network, not through that port.

4. **Start the stack**:

   ```bash
   docker compose up -d
   ```

5. **Verify**:

   ```bash
   curl https://mcp.yourdomain.com/sse
   ```

The image contains the server, the project's license and the bearing catalog. It does not contain the signals, trained models or reports of the working copy it is built from, or any machine manuals. `docker-compose.yml` mounts the repository's `data/`, `models/`, `reports/` and `resources/` folders into the container; with `docker run`, mount your own folders at `/app/data/signals`, `/app/models`, `/app/reports` and `/app/resources/machine_manuals`.

The image starts the server over stdio, the transport that `server.json` declares, and opens no port. `docker-compose.yml` runs it over SSE through `MCP_TRANSPORT=sse` and `MCP_HOST=0.0.0.0` and publishes port 8000 on `127.0.0.1`, not on other interfaces. With `docker run`, choose the transport the same way, and mount the folders the server reads and writes:

```bash
# stdio: an MCP client on this machine starts the container and talks to it over standard input
docker run -i --rm \
  -v "$PWD/data/signals:/app/data/signals:ro" \
  -v "$PWD/models:/app/models" -v "$PWD/reports:/app/reports" \
  -e PMM_LEDGER_DIR=/app/ledger -v pmm-ledger:/app/ledger \
  predictive-maintenance-mcp

# SSE, port published on this machine's loopback interface only
docker run -d -e MCP_TRANSPORT=sse -e MCP_HOST=0.0.0.0 -p 127.0.0.1:8000:8000 \
  -v "$PWD/data/signals:/app/data/signals:ro" \
  -v "$PWD/models:/app/models" -v "$PWD/reports:/app/reports" \
  -e PMM_LEDGER_DIR=/app/ledger -v pmm-ledger:/app/ledger \
  predictive-maintenance-mcp
```

When an MCP client starts the container, write absolute paths in place of `$PWD`: the client does not run a shell. Keep the asset health ledger on a volume, as above and in the compose recipe: in a container removed with `--rm`, its history is lost when the container stops. Over SSE the server reads signal files only when the operator sets `PMM_ALLOW_NETWORK_DATA_DIR_ACCESS=1` (see [Signal Files over a Network Connection](#signal-files-over-a-network-connection)). Select the transport and the port with `MCP_TRANSPORT` and `MCP_PORT` rather than with `--transport` and `--port`: the image's health check reads them to decide whether to probe, and which port.

The server does not authenticate its clients: anyone who can reach the port can call its tools. That includes a web page open in a browser on this machine, because the server checks the `Host` and `Origin` headers only when it binds a loopback address itself, and in the setups above it binds every interface inside the container. Over stdio the server treats every call as coming from this machine: a bridge or gateway that serves the container's standard input to other machines gives each of its callers every mounted file and the signal import tools. Before you make the server reachable from other machines, add authentication at the reverse proxy as [Authentication](#authentication) describes. Publishing the port on every interface makes the server reachable from other machines with no authentication.

The project's image workflow (`.github/workflows/docker-image.yml`) builds the image with `--build-arg TORCH_VARIANT=cpu`. That build installs the dependencies listed in `docker/requirements-cpu.txt`: the versions pinned in `uv.lock`, each verified against a recorded hash, with PyTorch replaced by its CPU-only build of the same version and without any NVIDIA, CUDA or Triton component. `docker compose` and a plain `docker build` use the default variant, which resolves the dependencies when the image is built; on Linux x86_64 that resolution can include NVIDIA, CUDA and Triton components. To build the CPU-only image yourself, run `docker build --build-arg TORCH_VARIANT=cpu -t predictive-maintenance-mcp .`.

GPU acceleration is outside the scope of the CPU-only image. If you add NVIDIA, CUDA or Triton components to an image you build, their own license terms apply.

The image does not include the native libraries that PDF rendering needs. In a container started from it, `generate_diagnostic_report` refuses any request whose `formats` include `pdf` and writes no diagnostic report file; a request for HTML alone is not affected.

---

## Option D — Azure App Service (Cloud)

For enterprises using Azure (no Docker needed):

### Using Azure App Service with Python

1. Create an **Azure App Service** (Python 3.11 runtime)

2. Deploy the code via Git or ZIP:

   ```bash
   az webapp up --name your-mcp-server --runtime "PYTHON:3.11" --sku B1
   ```

3. Set **Application Settings** (environment variables):

   | Setting | Value |
   |---------|-------|
   | `MCP_TRANSPORT` | `sse` |
   | `MCP_HOST` | `0.0.0.0` |
   | `MCP_PORT` | `8000` |

4. Set the **Startup command**:

   ```
   predictive-maintenance-mcp
   ```

5. Your endpoint: `https://your-mcp-server.azurewebsites.net/sse`

### Using Azure Container Instances (if Docker is allowed)

The project does not provide a prebuilt image. Build the image from this repository, push it to a container registry your subscription can pull from, and use its name in the command below.

```bash
az container create \
  --resource-group myResourceGroup \
  --name mcp-server \
  --image <your-registry>/predictive-maintenance-mcp:<tag> \
  --ports 8000 \
  --environment-variables MCP_TRANSPORT=sse MCP_HOST=0.0.0.0 MCP_PORT=8000
```

Add **Azure Application Gateway** or **Azure Front Door** for TLS termination.

---

## Connecting Microsoft Copilot Studio (Step-by-Step)

These steps follow Microsoft's documentation for adding an existing MCP server to a Copilot Studio agent ([Microsoft Learn](https://learn.microsoft.com/en-us/microsoft-copilot-studio/mcp-add-existing-server-to-agent)). They have not been verified end to end with this server. Copilot Studio supports the streamable HTTP transport and no longer supports SSE, so the `sse` settings in the options above do not apply to it.

### Prerequisites

- The MCP server runs with the streamable HTTP transport behind an HTTPS reverse proxy (see the options above). For Option A or B, start it with:

  ```bash
  predictive-maintenance-mcp --transport streamable-http --host 127.0.0.1 --port 8000
  ```

  For the Docker or Azure options, set `MCP_TRANSPORT=streamable-http` instead of `sse`.
- The endpoint is `https://mcp.yourdomain.com/mcp`.
- You have access to [Microsoft Copilot Studio](https://copilotstudio.microsoft.com/), and generative orchestration is turned on for the agent: Microsoft lists it as required for MCP.

### Step 1: Verify your server is reachable

From a machine outside your network, open the endpoint in a browser or with `curl`:

```
https://mcp.yourdomain.com/mcp
```

The server answers a plain request with a short JSON error, such as `Bad Request: Missing session ID` (HTTP 400) or `Not Acceptable: Client must accept text/event-stream` (HTTP 406). Either reply comes from the server and shows that the reverse proxy reaches it. A proxy error such as 502, or `421 Invalid Host header`, means it does not (see [Troubleshooting](#troubleshooting)). Behind a reverse proxy that requires authentication, a request without credentials is expected to get `401 Unauthorized` from the proxy instead (see [Troubleshooting](#401-unauthorized)).

### Step 2: Add the MCP server in Copilot Studio

On the agent's **Tools** page, select **Add a tool**, then **New tool**, and under **Create new** select **Model Context Protocol**.

Fill in the required fields:

| Field | Value |
|-------|-------|
| **Server name** | `Predictive Maintenance` |
| **Server description** | `Industrial machinery diagnostics: vibration analysis, bearing fault detection, ISO 20816 assessment, and predictive maintenance workflows` |
| **Server URL** | `https://mcp.yourdomain.com/mcp` |
| **Authentication** | See the [Authentication section](#authentication) below |

### Step 3: Choose authentication

Copilot Studio offers three authentication options:

| Option | When to use |
|--------|-------------|
| **None** | Internal/private networks, testing |
| **API Key** | Simple token-based access control |
| **OAuth 2.0** | Azure AD / Entra ID corporate SSO |

See the detailed [Authentication section](#authentication) below for configuration.

### Step 4: Test the connection

Select **Create**, create a connection when Copilot Studio asks for one, and select **Add to agent**. Microsoft's documentation describes the server then appearing as a tool on the agent's **Tools** tab, with the server's tools listed in its settings. Try a prompt like:

> "List all available vibration signals"

or

> "Analyze the FFT spectrum of baseline_1.csv"

Both prompts read signal files, so they need [the operator's opt-in](#signal-files-over-a-network-connection).

---

## Connecting Other MCP Clients

### Claude Desktop (Remote)

```json
{
  "mcpServers": {
    "predictive-maintenance": {
      "url": "https://mcp.yourdomain.com/sse"
    }
  }
}
```

### Streamable HTTP (MCP 2025-03-26 spec)

For newer clients that support the `streamable-http` transport:

```bash
predictive-maintenance-mcp --transport streamable-http --host 0.0.0.0 --port 8000
```

Endpoint: `https://mcp.yourdomain.com/mcp`

---

## Authentication

The MCP server itself does not enforce authentication — instead, authentication is handled at the **reverse proxy layer**. This is the standard pattern for MCP servers and gives you full control over the auth mechanism.

### Option 1: None (Internal Networks)

If the server is only accessible within your corporate network or VPN, no authentication may be needed. Select **None** in Copilot Studio.

### Option 2: API Key (via Reverse Proxy)

Add API key validation at the reverse proxy. The client sends a key in the `Authorization` header; the proxy validates it before forwarding to the MCP server.

#### Caddy with API Key

```
mcp.yourdomain.com {
    @no_api_key {
        not header Authorization "Bearer YOUR-SECRET-API-KEY-HERE"
    }
    respond @no_api_key 401 {
        body "Unauthorized"
        close
    }
    reverse_proxy 127.0.0.1:8000 {
        header_up Host {upstream_hostport}
    }
}
```

#### nginx with API Key

```nginx
server {
    listen 443 ssl;
    server_name mcp.yourdomain.com;

    ssl_certificate     /etc/ssl/certs/your-cert.pem;
    ssl_certificate_key /etc/ssl/private/your-key.pem;

    # API Key validation
    if ($http_authorization != "Bearer YOUR-SECRET-API-KEY-HERE") {
        return 401 "Unauthorized";
    }

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Connection '';
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 86400s;
    }
}
```

**In Copilot Studio**: Select **API Key** authentication, then enter your key.

### Option 3: OAuth 2.0 (Azure AD / Entra ID)

For corporate SSO with Azure AD (Entra ID):

#### 1. Register an application in Azure AD

1. Go to [Azure Portal](https://portal.azure.com) → **Azure Active Directory** → **App registrations** → **New registration**
2. Name: `Predictive Maintenance MCP Server`
3. Supported account types: **Accounts in this organizational directory only**
4. Register, then note the:
   - **Application (client) ID**
   - **Directory (tenant) ID**
5. Go to **Certificates & secrets** → **New client secret** → copy the value
6. Go to **Expose an API** → **Add a scope**:
   - Scope name: `mcp.access`
   - Who can consent: Admins and users
   - Display name: `Access MCP Server`
7. Go to **API permissions** → **Add a permission** → **My APIs** → select your app → add `mcp.access`

#### 2. Configure the reverse proxy to validate OAuth tokens

##### Caddy with OAuth (via caddy-security plugin)

```
{
    order authenticate before respond
    security {
        oauth identity provider azure {
            driver azure
            tenant_id YOUR_TENANT_ID
            client_id YOUR_CLIENT_ID
            client_secret YOUR_CLIENT_SECRET
            scopes openid profile email
        }
        authentication portal myportal {
            enable identity provider azure
        }
    }
}

mcp.yourdomain.com {
    authenticate with myportal
    reverse_proxy 127.0.0.1:8000 {
        header_up Host {upstream_hostport}
    }
}
```

##### nginx with OAuth (via oauth2-proxy)

Use [oauth2-proxy](https://oauth2-proxy.github.io/oauth2-proxy/) as a sidecar:

```bash
oauth2-proxy \
  --provider=oidc \
  --oidc-issuer-url=https://login.microsoftonline.com/YOUR_TENANT_ID/v2.0 \
  --client-id=YOUR_CLIENT_ID \
  --client-secret=YOUR_CLIENT_SECRET \
  --upstream=http://127.0.0.1:8000 \
  --http-address=0.0.0.0:4180 \
  --email-domain=yourdomain.com
```

Then point nginx at `http://127.0.0.1:4180`.

**In Copilot Studio**: Select **OAuth 2.0** authentication, then provide:

| Field | Value |
|-------|-------|
| **Client ID** | Your Azure AD Application (client) ID |
| **Client secret** | The client secret value |
| **Authorization URL** | `https://login.microsoftonline.com/YOUR_TENANT_ID/oauth2/v2.0/authorize` |
| **Token URL** | `https://login.microsoftonline.com/YOUR_TENANT_ID/oauth2/v2.0/token` |
| **Scope** | `api://YOUR_CLIENT_ID/mcp.access` |

Replace `YOUR_TENANT_ID` and `YOUR_CLIENT_ID` with your actual Azure AD values.

---

## Security Considerations

- **Always use HTTPS** in production — never expose HTTP MCP endpoints directly to the internet
- Use a **reverse proxy** (Caddy, nginx, IIS, Azure Front Door) for TLS termination
- Add **authentication** (API key or OAuth) for any server exposed outside your private network
- The server binds to `127.0.0.1` by default; use `--host 0.0.0.0` only behind a reverse proxy or firewall. The container image starts over stdio, and the compose recipe publishes its port on `127.0.0.1` only
- Signal files are closed to network clients unless the operator opts in: see [Signal Files over a Network Connection](#signal-files-over-a-network-connection). That setting is not authentication
- For a server that others reach over a network, use `mcp` 2.2.0 or newer. Older versions that this package still accepts have known security flaws
- In corporate environments, coordinate with your IT security team for network policies and firewall rules
- Rotate API keys periodically; use OAuth 2.0 for production multi-user environments

---

## Signal Files over a Network Connection

**Breaking default.** Network clients cannot read signal files unless the operator opts in. Over SSE or streamable HTTP, unless a call comes directly from the server's own machine through a loopback bind, `load_signal`, `list_signals` with `scope="disk"`, `assess_asset_change` with `reprocess=True` and the companion lookup of `generate_envelope_report` read no files, including files under the data directory. Every deployment in this guide is affected, the Docker Compose recipe among them, provided that a reverse proxy in front of a server bound to `127.0.0.1` sends the forwarding header described next.

A reverse proxy in front of a server bound to `127.0.0.1` must send `X-Forwarded-For` or `Forwarded`. Without one, and with a loopback `Host`, the server cannot tell the call from a direct local one, and this restriction does not apply. A forwarding header only marks a call as proxied: it authenticates nobody.

To serve files under the data directory to network clients, the operator sets:

```
PMM_ALLOW_NETWORK_DATA_DIR_ACCESS=1
```

**This setting is not authentication.** The server cannot tell who is calling, or whether a reverse proxy authenticated them. Set it only on a server whose network access you control, for example behind a reverse proxy that authenticates every request, or on a private network.

With the setting on, network clients reach only the data directory: absolute paths outside it, paths that leave it and links out of it stay refused (on Windows, `list_signals` with `scope="disk"` can still show the names of files behind a directory junction), and re-processing reads no recorded location outside it. The signal import tools stay refused over network connections whatever this setting says. The accepted values are `1`, `true`, `yes` and `on`; anything else leaves signal files closed. Stdio and direct loopback connections do not need it. Signals already held in memory, loaded by a local caller or created with `generate_test_signal`, stay available to every client, with their metadata.

The Caddy and nginx examples of Option A, the API-key examples and the Caddyfile of Option C were checked with these rules on one machine, over plain HTTP. The OAuth, TLS and remote-machine deployment examples have not been validated end-to-end.

---

## CLI Reference

```
predictive-maintenance-mcp [OPTIONS]

Options:
  --transport, -t  {stdio,sse,streamable-http}  Transport protocol (default: stdio)
  --host           HOST                          Bind address (default: 127.0.0.1)
  --port, -p       PORT                          Port number (default: 8000)

Environment Variables:
  MCP_TRANSPORT    Same as --transport
  MCP_HOST         Same as --host
  MCP_PORT         Same as --port
  PMM_ALLOW_NETWORK_DATA_DIR_ACCESS  Serve the data directory to network clients (not authentication)
```

CLI arguments take precedence over environment variables.

---

## Troubleshooting

### "Connection refused" from Copilot Studio

1. **Is the server running?** Check with `curl http://127.0.0.1:8000/mcp` from the server itself: a JSON error such as `Missing session ID` means it is running
2. **Is the reverse proxy forwarding?** Check with `curl https://mcp.yourdomain.com/mcp` from an external machine
3. **Firewall**: Ensure ports 443 (HTTPS) and 80 (HTTP, for Let's Encrypt) are open
4. **DNS**: Verify `mcp.yourdomain.com` resolves to your server's IP

### SSE connection drops / timeouts

- Ensure your reverse proxy has **buffering disabled** and a long read timeout (see nginx config above)
- For IIS: Set `responseBufferLimit="0"` and increase connection timeout
- Corporate firewalls may terminate idle connections — the MCP SSE protocol includes periodic keepalive events

### Copilot Studio does not discover tools

- Verify the URL ends in `/mcp` (not just the domain)
- Check that the server started with `--transport streamable-http` (not `sse` or `stdio`)
- Check the Copilot Studio logs for error details

### "421 Invalid Host header"

- The server is bound to `127.0.0.1`, `localhost` or `::1` and the proxy sent another `Host`, or a loopback `Host` without its port. Send a loopback `Host` with its port, as the [reverse proxy examples](#3-add-a-reverse-proxy-for-https) do
- A server bound this way also answers `403 Invalid Origin header` to an `Origin` that is not `http://` with a loopback name and a port, which includes browser-based clients sending their own `Origin`

### "401 Unauthorized"

- With the API-key or OAuth proxy examples, a request without credentials, such as the reachability check in the Copilot Studio steps, is expected to get this answer from the proxy before it reaches the server. To see the server's own reply, send the request with the credentials the proxy expects
- Verify the API key or OAuth token is correct
- Check that the `Authorization` header format matches what the reverse proxy expects (`Bearer <token>`)
- For OAuth: Verify the scope matches what was configured in Azure AD
