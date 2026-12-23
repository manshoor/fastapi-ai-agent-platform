"""prod_deploy.py in a process of its own, so that it can be signalled and killed.

/usr/bin/python3 reh_child.py <deploy|rollback> <commit>, from the rehearsal only.
"""

import os
import sys
from runpy import run_path

import reh_host

if __name__ == "__main__":
    reh_host.check_runner(dict(os.environ), os.getuid())
    script = run_path(str(reh_host.WORK / "checkout" / "scripts" / "prod_deploy.py"))
    run = reh_host.faked_run(script["_run"], reh_host.Signature.ACCEPTED)
    sys.exit(script["main"](sys.argv[1:], run, reh_host.fake_fetch, reh_host.PROJECT))
