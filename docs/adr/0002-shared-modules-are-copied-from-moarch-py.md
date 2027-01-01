# Shared modules are copied from moarch-py

`file_plan.py`, `project_files.py`, `uv_runner.py`, `refresh.py`, `terminal.py` and `changelog.py`
began as copies of moarch-py's. A package both tools depend on was the alternative, but it would be
a third thing to release, and every change to it could break either tool. A fix to one of these
files is worth checking in the other repository.
