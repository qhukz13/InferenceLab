# Documentation quotes for prebuilt-binaries.md

Read on 2026-12-11 (about 20:58–21:00Z) through a web-fetch subagent. Each entry has a verbatim quote and its URL. All are public documentation pages. Nothing was logged in and no credentials were used.

1. **GitHub Actions billing.**
   - Quote: "The use of standard GitHub-hosted runners is free:", followed by the bullet "In public repositories".
   - URL: https://docs.github.com/en/billing/concepts/product-billing/github-actions
2. **Standard runner for public repositories.**
   - Quote (table row): "Linux | 4 | 16 GB | 14 GB | x64 | ubuntu-latest, ubuntu-24.04, ubuntu-22.04, ubuntu-26.04".
   - Quote: "Use of the standard GitHub-hosted runners is free and unlimited on public repositories."
   - URL: https://docs.github.com/en/actions/reference/runners/github-hosted-runners
3. **Limits.**
   - Quote: "Each job in a workflow can run for up to 6 hours of execution time."
   - Workflow run limit: "35 days / workflow run".
   - URL: https://docs.github.com/en/actions/reference/limits
4. **Releases.**
   - Quote: "Each file included in a release must be under 2 GiB."
   - Quote: "There is no limit on the total size of a release, nor bandwidth usage."
   - URL: https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases
5. **Actions acceptable use** (GitHub Terms for Additional Products and Features, Actions section).
   - Quote: "Actions should not be used for:" … "Any activity that places a burden on our servers ... (for example, don't use Actions as a content delivery network or as part of a serverless application); or" "If using GitHub-hosted runners, any other activity unrelated to the production, testing, deployment, or publication of the software project associated with the repository where GitHub Actions are used."
   - URL: https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features
6. **NVIDIA CUDA compatibility.**
   - (a) Table 1 row: "CUDA 13.x | >= 580 | N/A (backward compatibility applies for newer drivers)". The table gives one minimum for the whole 13.x family.
   - (b) Minor-version compatibility caveats:
     - "Applications that compile device code to PTX will not work on older drivers."
     - "If the application requires PTX then administrators have to upgrade the installed driver."
     - The table on why-cuda-compatibility.html lists minor-version compatibility as "No PTX (requires SASS), NVCC target architecture required".
   - URLs: https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html, https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html
