# Security Policy

## Reporting a Vulnerability

Please report security issues privately using GitHub Security Advisories or by contacting the maintainer (`prathamesh.k2004@gmail.com`) before public disclosure.

## Artifact & Serialization Safety

`hyperdem` enforces **pickle-free inference artifacts**:
- Model weights are stored exclusively in `safetensors` format.
- Metadata and provenance manifests are validated using strict Pydantic v2 schemas (`extra="forbid"`).
- Downloaded or local checkpoints verify `SHA-256` checksums and canonical DEM fingerprints (`dem_topology_sha256`, `dem_exact_sha256`) prior to deserialization.
- Never load untrusted `.pt`/`.pth` files with `weights_only=False`.
