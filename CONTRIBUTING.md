# Contributing

[日本語](CONTRIBUTING.ja.md)

## Pull requests

This repository does not take pull requests from outside its collaborators (GitHub's setting allows them only). A change here often means converting the models again on each NPU (Apple's Neural Engine, AMD's, Intel's, Qualcomm's), checking the pictures and the numbers on those machines, raising the recipes' versions and pinning the conversions again ([docs/model-recipes.md](docs/model-recipes.md)). That cannot be done from a pull request alone.

## Issues

Bugs, requests and questions are welcome as [issues](https://github.com/shibukawa/bonsaiai/issues).

- When a command fails, `go run ./cmd/bonsaiai issue` writes a draft issue about it: the command, its error, the end of its log and this machine's NPU (`bonsaiai status`). The home folder, the user's and the machine's names, the sources' addresses and tokens are hidden. Nothing is sent until you press the button on GitHub's page
- Otherwise, please write the machine (the CPU and its NPU, the memory, the OS), the command and what it printed

## License

The code is under [Apache-2.0](LICENSE). Model weights follow their own licenses.
