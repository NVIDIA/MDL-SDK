# MDLTL compiler corpus

`test_corpus.cpp` discovers `.mdltl` files recursively in each directory:

- `parsing/valid`: accepted by the parser. Names need not resolve.
- `parsing/invalid`: rejected by the parser, with checked compiler diagnostics.
- `type_checking/valid`: accepted by the parser and the compiler.
- `type_checking/invalid`: accepted by the parser, then rejected during semantic checking.
- `normalization/valid`: accepted with mixer normalization and mixer warnings enabled.
- `linting/invalid`: rejected with mixer normalization and overlap checking enabled.

Every directory must contain at least one fixture. Add files or subdirectories
without changing the test source or build lists. Keep each fixture focused and
independent. Semantic fixtures can import modules from `shaders/mdl` and the
corpus's `modules` directory.

Place `// expect-error: message substring` on the line where an error is expected.
For malformed tokens such as unterminated strings and block comments, place
`// expect-error-next-line: message substring` on the preceding line instead.
This keeps annotations outside the malformed token without changing its contents.
Every invalid fixture needs at least one error annotation; valid fixtures have
no error annotations. For other severities, use `expect-warning`, `expect-hint`,
or `expect-info` with the same syntax. To check several diagnostics at one source
line, place separate annotations at the end of the file using an explicit line
number, for example `// expect-warning@16: unused variable: c`.

Each annotation must match exactly one diagnostic of that severity on that line.
Unexpected errors,
missing errors, wrong line numbers, and errors without a source location/excerpt
fail the test. The source excerpt must reproduce the diagnostic's source line,
and its caret must align with the reported column. By default, non-error
severities are checked only when the file has expectations for that severity.
Add `// check-all-diagnostics` to reject every unannotated diagnostic, including
warnings, hints, and informational messages. Migrated diagnostic fixtures use
this strict mode to preserve their original diagnostic counts.
The message substring describes the public compiler diagnostic, including the
recursive-descent parser diagnostic for syntax errors. Annotations are ordinary
comments; do not put the marker in a string literal or a block comment.

Parsing fixtures use parser-only entry points. Invalid parsing fixtures also run
the compiler to verify the annotated diagnostic. Semantic fixtures run the normal
compiler pipeline with default normalization/lint options; the normalization
and linting phases enable the options described above. No fixture generates
C++ code. Keep semantic failures focused on type checking rather than import or
lint failures; a successful parser preflight enforces the syntax boundary.

Corpus filenames describe their intent without numeric prefixes.
`modules/Custom_material.mdl` supplies the custom material used by import
fixtures. The shared-compiler regression
compiles all `type_checking/valid` fixtures in one compiler invocation.

The production-sized rule sets live under `type_checking/valid/real_world`.
For any corpus fixture containing `nvidia::df rules start/end` markers, the
runner blanks the markers and enclosed lines before parsing or compilation.
This excludes rules requiring unavailable `nvidia::df` definitions while
preserving source line numbers. Marker pairs must be balanced and non-nested.
Filtered copies are written under `corpus_filtered` in the test's build working
directory, retaining their corpus-relative paths. Both individual compilation
and the shared-compiler test use the filtered copies. Original fixtures remain
unchanged; no C++ code is generated.

Build target: `prod-bin-mdltlc-test_corpus` (CMake), `test_corpus` (GNU Make).

Code generation is tested separately by `test_golden` using these same valid
semantic fixtures. See `../generated_golden/README.md` for baseline comparison
and regeneration. The corpus test itself continues to disable code generation.

```powershell
cmake --build C:\dev\mdl-sdk-trunk-dev --config Debug --target prod-bin-mdltlc-test_corpus -- /m /v:minimal
ctest --test-dir C:\dev\mdl-sdk-trunk-dev -C Debug -R '^prod-bin-mdltlc-test_corpus$' --output-on-failure
```
