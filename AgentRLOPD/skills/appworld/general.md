# AppWorld general execution skills

Read the task constraints and identify the relevant apps, objects, filters,
dates, ordering and requested side effects before acting. Discover APIs through
the available api_docs interfaces instead of inventing endpoint names or
parameters. Consult the specification before the first unfamiliar call.

Obtain the supervisor's account information through the supervisor APIs.
Authenticate as the supervisor for operations that require authentication.
Store useful returned values in Python variables; the REPL persists them across
turns. Print only the fields needed for the next decision. Account for
pagination, empty results, API error messages and similarly named objects.

Before modifying an object, resolve its exact identifier and verify it matches
all user constraints. Avoid repeating side effects merely because a previous
response was long. Inspect the resulting state when necessary to check whether
the intended operation completed. Do not infer success from an action's name.

Keep each response executable and place the intended Python code in one
nonempty <code> block. Use API results to choose the next step. Do not claim
completion before satisfying every requested constraint; then use the
supervisor completion interface, supplying an answer if the task asks one.

These are task-independent adaptation hints written for this integration.
They contain no task solutions, hidden evaluator results, or test-specific hints.
