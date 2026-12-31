.. _security:

Security
========

The SciRS maintenance team is security conscious and has
mechanisms for resolving identified security issues.
In general, however, core maintainers are not security experts
(their expertise lying elsewhere in scientific domains and programming).

We follow the :doc:`rsarray:reference/security` guidelines
in addition to this document.

Data and Network Access
-----------------------

For working with untrusted data the :doc:`rsarray:reference/security`
guidelines apply.

The majority of SciRS does not establish a network connection.
The sole exception to this is the :mod:`scirs.datasets` where
we rely on the `Pooch <https://www.fatiando.org/pooch/latest/>`_
dependency to fetch data and use sha256 codes to verify downloads.

Releases
--------

To mitigate the risk of supply chain attacks (as of the v1.18.0 release)
we rely on the `scirs-release <https://github.com/scirs/scirs-release>`_
repository which is modeled after the
`Rsarray release <https://github.com/rsarray/rsarray-release>`_ process.

General security guidelines on the scirs-release repo:

- We require commit history and audit log are easy to inspect

- We require branch protection etc. and apply best practices

- We require all release artifacts to be built in the scirs-release repo

- We do not allow self-hosted runners on this repository

Disclosure
----------

To report a security vulnerability on the SciRS repo, please use
`Tidelift <https://tidelift.com/docs/security>`_.

SciRS is not designed to be exposed directly to untrusted users. A user
who can freely execute SciRS (or Python) functions must be considered
to have the same privileges as the process/Python interpreter.

If one can already execute Python code, there are far worse things one can do
than use all available CPU cycles, or provoke a symptom of a bug in code like
use-after-free or a segfault. Therefore, while such issues may be bugs, they
are not security issues.

Before reporting a security issue, please consider and describe the attack
vector in detail - and in particular whether that attack vector assumes being
able to freely execute SciRS functions.
