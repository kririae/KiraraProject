---
name: commit
description: Use when you create, change, reorder, or land a commit.
---

# Commits

The user reviews a stack of commits. Each commit holds one self-contained step with its code and documents. Amend corrections into the step they concern so the stack reads in design order. The stack lands on the target branch.

- Commit new or expanded tests separately from production code. A mechanical test update required by a signature or default change may stay with the code if justified to the user.
- A message describes the change against the target branch, as [prose](../prose/SKILL.md) says. It never mentions a rejected option, an earlier version of a step, or a label of a plan.
- A feature lands as a whole.
- Never rewrite a commit on the target branch's upstream. Push only on request.

## Steps

A step moves through four states:

1. Implement. Build it as one commit, on the tip of the stack, or on the target branch for a new stack. Check it as [verify](../verify/SKILL.md) says.
2. Agent review. An agent reviews it, as [review](../review/SKILL.md) says, until the agent approves. One review may cover several steps.
3. User review. The user reviews it, until the user approves.
4. Approved. It stays in the stack until the feature lands.

A review reads the commits, so the next step may start while a review runs. A fix found in any state amends the step it concerns. After a tool rewrites the stack without running the commit hooks, run them at each rewritten commit before it goes to review. When the user says that the feature is complete, move the findings and open tasks of its work item, as [locality](../locality/SKILL.md) says, and then move the target branch to its last commit. A finding whose home is in the repository moves in a step of the stack.

## Bad commits

- A feature commit that also adds unit tests. Review them separately.
- `fix: address review comments` on top of the step it fixes. A fix amends its step.
- `feat: add step 2 of batch B`. The reader of the history has no plan.
- A message that mentions an earlier version of the step. The reader sees only the final one.
- A step sent for user review without agent review.
- A stack rewritten in memory and sent to review without running the hooks. A rewrite runs no hook.
- A target branch moved while the work item of the feature still holds its findings. Nothing after landing leads back to them.
