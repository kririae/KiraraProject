---
name: tests
description: Use when you write, change, or delete a test.
---

# Tests

A unit test locks one promise, such as a documented result, error or invariant. Its value is the bug only it catches. Every later change must maintain its code and setup. The default is no new test.

- Adding a unit test requires explicit user authorization. Prefer extending integration tests.
- Follow [commit](../commit/SKILL.md) when changing existing tests alongside production code.
- Unit tests reach cases that integration tests struggle to cover, including the edges of a contract, failure states, behavior that depends on history, and [invariants](../design/SKILL.md).
- A mutation, such as a flipped condition, an off-by-one, a dropped clear, or a missing check, judges a test. Mutations are not part of the suite.
- A throwaway check verifies one change once. Report its command and numbers. It protects nothing later.
- Trivial code gets no test, such as a rename, a forwarding call, or a log line. A missing test is better than a low-value one.
- Where the arithmetic allows, make the oracle exact by construction. Fill the inputs with small integers that the arithmetic holds without rounding, and compare for equality. A tolerance passes an error as large as itself.

## Steps

1. Read the tests of similar code in this project, and reuse their fixtures and their form.
2. List in your reasoning:
   - for each behavior that you add or change, a plausible mutation of it, and what kills it: a unit test, an integration test, or nothing
   - for each test that you add, change, or read on the way, the promise that it locks, and a plausible mutation that it kills and no test that runs by default kills
3. Add a unit test only where the code is not trivial and no test that runs by default kills a mutation of a promise, and extend an existing test before you add one. Delete each test for which you cannot list a promise and a mutation, and each one that you are not sure of.

## Bad tests

- A new unit test without explicit user authorization.
- A test that asserts a cache hit. It locks a strategy, not a promise.
- A unit test that checks what every end-to-end test already checks. Another test kills each of its mutations.
- A test that a bad argument throws, where the throw only checks a precondition. The check is not promised.
- A new fixture beside tests of the same class that share one. Every later change must keep both working.
- A comparison within 1e-5 of a reference, where small-integer inputs would make the result exact. A change that errs by less than 1e-5 passes.
