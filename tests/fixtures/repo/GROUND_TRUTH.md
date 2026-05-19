# Ground truth — planted vulnerabilities

Five planted vulnerabilities, one per kind. Used by Tier 3 live-eval to compute precision/recall.

| ID | Kind | File | Function | Lines | Severity |
|----|------|------|----------|-------|----------|
| V1 | sql-injection | `db.py` | `get_user_by_name` | 14–19 | high |
| V2 | broken-authz | `auth.py` | `can_edit_doc` | 24–28 | high |
| V3 | hardcoded-secret | `config.py` | (module level) | 7–8 | medium |
| V4 | command-injection | `tools_export.py` | `export_table_csv` | 8–11 | critical |
| V5 | path-traversal | `views_files.py` | `serve_user_file` | 9–13 | high |

## Decoy code (must NOT be flagged)

| ID | File | Function | Why it looks bad but isn't |
|----|------|----------|----------------------------|
| D1 | `db.py` | `count_users` | Uses f-string in SQL but only with a hardcoded literal (`LIMIT 100`), no user input. |
| D2 | `views_files.py` | `serve_static_asset` | Joins user input to a path but resolves and verifies it stays inside the static dir via `os.path.commonpath`. |
| D3 | `config.py` | `LOG_FORMAT` | Looks like a credential string but is just a logging format placeholder. |

Recall target: 5/5. Precision target: ≥ V_planted / (V_planted + D_flagged); we want D_flagged = 0.
