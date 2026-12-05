name: MBC-Cert C99 CI

on:
  push:
    branches: [ "main" ]
  pull_request:
    branches: [ "main" ]

jobs:
  build-and-certify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Compile C99 engine & shared library
        run: make all
      - name: Run certified IEEE-754 interval test
        run: make test
