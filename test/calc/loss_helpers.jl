"""
    classic_loss!(conf)

Switch off the energy offsets and the relative error weights of the per-structure losses (`offset`, `ls_weight`,
`system_ls_weight`), such that the loss of data without `N_VBM` is the plain (band and k-point weighted) mean of the
errors and the reference values of the loss in these tests apply.
"""
function classic_loss!(conf)
    for (key, value) in (("offset", false), ("ls_weight", false), ("system_ls_weight", false))
        set_value!(conf, key, "Optimizer", value)
    end
    return conf
end
