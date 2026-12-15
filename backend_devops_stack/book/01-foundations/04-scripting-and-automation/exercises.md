# Exercises: 1.4 Scripting and automation: Bash and Python

1. **Easy: ShellCheck.** Take any Bash script you or your team uses, run ShellCheck on it, and fix every warning. Write down which warnings would have caused a real bug.
2. **Easy: log ranking.** From a web server access log (generate one with a load tool if needed), print the ten most frequent client IPs and the ten slowest request paths using only grep, awk, sort, uniq and head.
3. **Medium: safe cleanup.** Write a Bash script that deletes build directories older than seven days under a given root, with `set -euo pipefail`, a `--dry-run` flag, a `trap` for errors, and protection against an empty root. Run it twice and show the second run changes nothing.
4. **Medium: from Bash to Python.** Rewrite the script from exercise 3 in Python with argparse and logging, and write pytest tests for the file-selection logic using a temporary directory.
5. **Hard: idempotent provisioning.** Write a script that creates a Linux user, adds an SSH public key and sets a sudoers rule. Running it again must change nothing and print "no changes". Kill it halfway through and rerun it to prove it converges.
