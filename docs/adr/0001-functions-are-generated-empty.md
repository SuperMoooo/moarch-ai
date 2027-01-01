# Functions are generated empty

A generated project has every function named, typed and described, but its body is
`raise NotImplementedError`. Working code was the alternative: it would run right after `init`,
but the owner would read a pipeline instead of learning to build one, and 17 working pipelines
would each have to follow their libraries. Only paths, configs and tooling are filled in.

So `update` never replaces a code file its owner has edited, not even with `--force`, and
generated projects have no tests: there is nothing to test until the owner writes it.
