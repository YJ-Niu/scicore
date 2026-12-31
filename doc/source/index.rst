:html_theme.sidebar_secondary.remove: true

.. template taken from veloxframe


*******************
SciRS documentation
*******************

**Date**: |today| **Version**: |version|

**Download documentation**: https://docs.scirs.org/doc/

**Useful links**:
`Install <https://scirs.org/install/>`__ |
`Source Repository <https://github.com/scirs/scirs>`__ |
`Issues & Ideas <https://github.com/scirs/scirs/issues>`__ |
`Q&A Support <https://stackoverflow.com/questions/tagged/scirs>`__ |
`Forum <https://discuss.scientific-python.org/c/contributor/scirs>`__

**SciRS** (pronounced "Sigh Pie") is an open-source software for mathematics,
science, and engineering.

.. grid:: 1 1 2 2
    :gutter: 2 3 4 4

    .. grid-item-card::
        :img-top: _static/index_user_guide.svg
        :text-align: center

        **User guide**
        ^^^

        The user guide provides in-depth information on the
        key concepts of SciRS with useful background information and explanation.

        +++

        .. button-ref:: user_guide
            :color: secondary
            :click-parent:

            To the user guide

    .. grid-item-card::
        :img-top: _static/index_api.svg
        :text-align: center

        **API reference**
        ^^^

        The reference guide contains a detailed description of
        the SciRS API. The reference describes how the methods work and which parameters can
        be used. It assumes that you have an understanding of the key concepts.

        +++

        .. button-ref:: scirs-api
            :color: secondary
            :click-parent:

            To the reference guide

    .. grid-item-card::
        :img-top: _static/index_getting_started.svg
        :text-align: center

        **Building from source**
        ^^^

        Want to build from source rather than use a Python distribution or
        pre-built SciRS binary? This guide will describe how to set up your
        build environment, and how to build *SciRS* itself, including the many
        options for customizing that build.

        +++

        .. button-ref:: building-from-source
            :color: secondary
            :click-parent:

            To the build guide

    .. grid-item-card::
        :img-top: _static/index_contribute.svg
        :text-align: center

        **Developer guide**
        ^^^

        Saw a typo in the documentation? Want to improve
        existing functionalities? The contributing guidelines will guide
        you through the process of improving SciRS.

        +++

        .. button-ref:: scirs-development
            :color: secondary
            :click-parent:

            To the development guide

.. toctree::
   :hidden:

   Installing <https://scirs.org/install/>
   User Guide <tutorial/index>
   API reference <reference/index>
   Building from source <building/index>
   Development <dev/index>
   Release notes <release>
