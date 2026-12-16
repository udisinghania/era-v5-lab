# G5: make MTP objective explicit and document seed-match verification

The accepted harness optimized NTP + MTP while loss.train_on described NTP only.
This follow-up makes the existing MTP weight explicit (1.0), adds loss_total,
and preserves loss as the historical NTP alias. It adds objective/gradient tests,
weight validation and the reviewer-requested two-run comparison command.

Architecture, dense expert execution, config format, seed and smoke fixture are
preserved. Production dimensions remain open. This is a proposal for team review;
no changes have been pushed or merged.

See VERIFICATION.json for executed checks and dependency limitations. Only files
listed in CHANGED_FILES.txt are PR changes. The included tiny override is unchanged
support context. Rebase/recheck against current lab main before submission.
