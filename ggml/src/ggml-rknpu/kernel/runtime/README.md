# RK3588 runtime sources

This directory contains the source files linked by the RK3588 backend and their private headers.
They come from the repository snapshots of rocket-userspace and rknpu-submit, based on commits
`3f20be2ef174035f5ae3510fbe75212e132a93bf` and `77d27cab84b8ae9b29623230a4fb9413330f56d7`,
respectively. The `rknpu_provider.c`, `rknpu_submit.h` and `rknpu_uapi.h` files are from
rknpu-submit. The other C sources and headers are from rocket-userspace.

See [LICENSE.rocket-userspace](LICENSE.rocket-userspace) and
[LICENSE.rknpu-submit](LICENSE.rknpu-submit) for the original license notices.
