# Security

Found a problem? Use **Security**, **Report a vulnerability** on GitHub. If that button is missing, open an issue that asks for a
private contact, without the details.

## What protects the live apps

| Risk | Protection |
|---|---|
| Strangers use the API | Every endpoint except `/health` and the docs needs a key in the `X-API-Key` header. Without a key on the server, the API refuses everyone |
| Guessing a key | Render makes a long random key. The comparison takes the same time for every wrong key |
| One caller overloads the API | 30 calls per minute and 2,000 per day for each key, 4 predictions at once, 200 KB per request, 20,000 characters per prompt |
| Prompts leak | Prompts are not stored or logged. `/metrics` holds counts only. Telemetry of ONNX Runtime and Streamlit is off |
| Data is read on the way | Both hosts send plain HTTP visitors to HTTPS |
| Other websites call the API from a visitor's browser | No cross-origin access is allowed |
| A break-in through the container | It runs as a user without rights to change the app, and holds only the files it needs |
| A dependency is swapped | `uv.lock` holds a hash for each package. The embedding model and the GitHub actions are fixed to exact versions |
| A dependency becomes unsafe | `Tests` on GitHub scans packages and code on every push and every Monday |

**To change the key:** open the service on Render, then **Environment**, and edit `API_KEYS`. Several keys are separated by
commas, so a new key can work next to the old one until every caller has moved.

## Review of 31 December 2026

Checked: all code (by hand and with bandit), all packages (pip-audit), the whole git history for secrets, the container, and
both live sites with a small number of harmless requests.

| Finding | Severity | Result |
|---|---|---|
| The API had no login and no rate limit | High | Fixed |
| Many calls at once could use up the memory of a small host | Medium | Fixed: 4 predictions run at once. 40 calls at the same moment peaked at 439 of 512 MB |
| The embedding model came from a moving version | Medium | Fixed: exact version, same file as before |
| ONNX Runtime started its telemetry on import, before the code switched it off | Low | Fixed |
| Dashboard errors could show code details to visitors | Low | Fixed: visitors see only the kind of error |
| SHA-1 names a cache file | None | Marked as not for security |
| CVE-2026-92786 in LightGBM, no fixed version yet | Not reachable | Needs a harmful model file. The apps load only the models in this repository |
| CVE-2026-137940 in Pillow, no fixed version yet | Not reachable | Needs `ImageMath` on a harmful image. The apps open no images |

The weekly scan fails as soon as a fixed version of either package exists.

## Accepted risks

- **The dashboard is public**, and so is its What-if page. It runs the same predictions without a key, so a visitor could
  slow it down. No data or money is at stake. To close it, change the sharing setting on Streamlit Community Cloud.
- **`artifacts/serving.joblib` is a pickle file.** Loading one can run code, so load it only from a source you trust. Treat
  a pull request that changes it like a change to the code.
- **Rate limits and metrics live in memory.** They restart with the service and count per process. More than one instance needs
  a shared store such as Redis.
- **One key gives full use.** There are no users or roles.
- **The API docs are public.** They show the interface, not data.
