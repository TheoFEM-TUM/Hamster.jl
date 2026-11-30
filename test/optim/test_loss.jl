@testset "Normal loss" begin
    # Test 1: MSE
    y = rand(2, 4)
    ŷ = rand(2, 4)

    mse(y, ŷ) = mean(@. (y - ŷ)^2)
    mae(y, ŷ) = mean(@. abs(y - ŷ))

    loss_1 = Loss(2)
    @test loss_1(y, ŷ) ≈ mse(y, ŷ)
    @test Hamster.backward(loss_1, y, ŷ) ≈ FiniteDiff.finite_difference_gradient(y->loss_1(y, ŷ), y)

    # Test 2: MAE
    y = rand(2, 4)
    ŷ = rand(2, 4)

    loss_2 = Loss(1)
    @test loss_2(y, ŷ) ≈ mae(y, ŷ)
    @test Hamster.backward(loss_2, y, ŷ) ≈ FiniteDiff.finite_difference_gradient(y->loss_2(y, ŷ), y)

    # Test 3: wMSE
    y = rand(2, 4)
    ŷ = rand(2, 4)
    wE = rand(2)
    wk = rand(4)

    loss_3 = Loss(wE, wk, 2)
    @test loss_3(y, ŷ) ≈ 1/(sum(wk) * sum(wE))*( (y .- ŷ).^2 * wk ) ⋅ wE
    @test Hamster.backward(loss_3, y, ŷ) ≈ FiniteDiff.finite_difference_gradient(y->loss_3(y, ŷ), y)

    # Test 4: wMAE
    y = rand(2, 4)
    ŷ = rand(2, 4)
    wE = rand(2)
    wk = rand(4)

    loss_4 = Loss(wE, wk, 1)
    @test loss_4(y, ŷ) ≈ 1/(sum(wk) * sum(wE))*( abs.(y .- ŷ) * wk ) ⋅ wE
    @test Hamster.backward(loss_4, y, ŷ) ≈ FiniteDiff.finite_difference_gradient(y->loss_4(y, ŷ), y)

    # Test 5: MAE from config
    conf = get_empty_config()
    set_value!(conf, "loss", "Optimizer", "MAE")
    loss_5 = Loss(2, 4, conf)
    @test loss_5.n == 1
    @test loss_5.N == 8
    @test loss_5.wE == [1, 1]
    @test loss_5.wk == [1, 1, 1, 1]

    # Test 6: MSE from config
    conf = get_empty_config()
    set_value!(conf, "loss", "Optimizer", "MSE")
    loss_6 = Loss(2, 4, conf)
    @test loss_6.n == 2
    @test loss_6.N == 8
    @test loss_6.wE == [1, 1]
    @test loss_6.wk == [1, 1, 1, 1]

    # Test 7: weights as array
    conf = get_empty_config()
    set_value!(conf, "wE", "Optimizer", "1 2")
    set_value!(conf, "wk", "Optimizer", "3 4 5 6")

    loss_7 = Loss(2, 4, conf)
    @test loss_7.wE == [1, 2]
    @test loss_7.wk == [3, 4, 5, 6]

    # Test 8: individual weights
    conf = get_empty_config()
    set_value!(conf, "wE_2", "Optimizer", 2)
    set_value!(conf, "wk_2", "Optimizer", 2)
    set_value!(conf, "wk_4", "Optimizer", 4)

    loss_8 = Loss(2, 4, conf)
    @test loss_8.wE == [1, 2]
    @test loss_8.wk == [1, 2, 1, 4]

    # Test 9: combine and overwrite
    conf = get_empty_config()
    set_value!(conf, "wE", "Optimizer", "2 1")
    set_value!(conf, "wE_2", "Optimizer", 2)
    set_value!(conf, "wk", "Optimizer", "2 2 2 2")
    set_value!(conf, "wk_2", "Optimizer", 3)
    set_value!(conf, "wk_4", "Optimizer", 3)

    loss_9 = Loss(2, 4, conf)
    @test loss_9.wE == [2, 2]
    @test loss_9.wk == [2, 3, 2, 3]

    # Test 10: test Regularization without barrier
    x = rand(10)
    reg_1 = Regularization(0., 1e-5, 1)

    @test reg_1(x) ≈ 1e-5 * sum(x)
    @test Hamster.backward(reg_1, x) ≈ FiniteDiff.finite_difference_gradient(x->reg_1(x), x)

    reg_2 = Regularization(0., 1e-6, 2)
    @test reg_2(x) ≈ 1e-6 * sum(x.^2)
    @test Hamster.backward(reg_2, x) ≈ FiniteDiff.finite_difference_gradient(x->reg_2(x), x)

    # Test 11: Test Regularization with barrier
    x = rand(10)
    reg_3 = Regularization(1.1, 1e-5, 2)
    @test reg_3(x) ≈ 0
    @test Hamster.backward(reg_3, x) ≈ FiniteDiff.finite_difference_gradient(x->reg_3(x), x)

    x_2 = rand(10) .+ 1.2
    @test reg_3(x_2) ≈ 1e-5 * sum((x_2 .- 1.1).^2)
    @test Hamster.backward(reg_3, x_2) ≈ FiniteDiff.finite_difference_gradient(x->reg_3(x), x_2)

    x_3 = rand(10)
    reg_4 = Regularization(0.5, 1e-5, 2)
    @test reg_4(x_3) ≈ 1e-5 * mapreduce(y -> abs(y) > 0.5 ? (y-0.5)^2 : 0., +, x_3)
    @test Hamster.backward(reg_4, x_3) ≈ FiniteDiff.finite_difference_gradient(x->reg_4(x), x_3)

    # Test 11b: the penalty depends on |x| (negative parameters are pulled towards zero, too)
    x_4 = [-1.6, -0.8, -0.3, 0.3, 0.8, 1.6]
    for (b, n) in [(0., 1), (0.5, 1), (0.5, 2), (0.5, 3)]
        reg = Regularization(b, 1e-3, n)
        @test reg(x_4) ≈ 1e-3 * sum(y -> abs(y) > b ? (abs(y) - b)^n : 0., x_4)
        @test reg(-x_4) ≈ reg(x_4)
        @test Hamster.backward(reg, -x_4) ≈ -Hamster.backward(reg, x_4)
        @test all(Hamster.backward(reg, x_4) .* x_4 .≥ 0)
        @test Hamster.backward(reg, x_4) ≈ FiniteDiff.finite_difference_gradient(x->reg(x), x_4)
    end

    # Test 12: Test Regularization from conf
    conf = get_empty_config()
    set_value!(conf, "lambda", "Optimizer", 1e-5)
    set_value!(conf, "barrier", "Optimizer", 1)
    set_value!(conf, "lreg", "Optimizer", 1)
    reg = Regularization(conf)
    @test reg.λ == 1e-5
    @test reg.b == 1
    @test reg.n == 1

    # Test 13: Test weight ranges
    @test Hamster.get_weight_index_from_key("wk_1-3") == 1:3
    @test Hamster.get_weight_index_from_key("wE_5-9") == 5:9
    @test Hamster.get_weight_index_from_key("wE_5") == 5:5

    conf = get_empty_config()
    set_value!(conf, "wE_5-8", "Optimizer", 0.1)
    set_value!(conf, "wE_5", "Optimizer", 0.2)
    set_value!(conf, "wk", "Optimizer", "2 2 2 2")
    set_value!(conf, "wk_3-4", "Optimizer", 1)

    loss_13 = Loss(8, 4, conf)
    @test loss_13.wE == [1, 1, 1, 1, 0.2, 0.1, 0.1, 0.1]
    @test loss_13.wk == [2, 2, 1, 1]
end

@testset "Hr loss" begin
    mse(y, ŷ) = mean(@. (y - ŷ)^2)
    mae(y, ŷ) = mean(@. abs(y - ŷ))
    Hr_mse(Hr_1, Hr_2) = mean([mse(H1, H2) for (H1, H2) in zip(Hr_1, Hr_2)])
    Hr_mae(Hr_1, Hr_2) = mean([mae(H1, H2) for (H1, H2) in zip(Hr_1, Hr_2)])

    Hr_1 = [rand(4, 4) for _ in 1:4]
    Hr_2 = [rand(4, 4) for _ in 1:4]
    
    # Test 1: test MAE loss
    loss = Loss(1)
    @test Hr_mae(Hr_1, Hr_2) ≈ loss(Hr_1, Hr_2)
    dL_dHr = Hamster.backward(loss, Hr_1, Hr_2)
    dL_dHr_true = [FiniteDiff.finite_difference_gradient(Hr->mae(Hr, Hr_2[i]), Hr_1[i])/length(Hr_1) for i in eachindex(Hr_1)]
    @test all([dL_dHr ≈ dL_dHr_true for i in eachindex(dL_dHr)])

    # Test 2: test MSE loss
    loss = Loss(2)
    @test Hr_mse(Hr_1, Hr_2) ≈ loss(Hr_1, Hr_2)
    dL_dHr = Hamster.backward(loss, Hr_1, Hr_2)
    dL_dHr_true = [FiniteDiff.finite_difference_gradient(Hr->mse(Hr, Hr_2[i]), Hr_1[i])/length(Hr_1) for i in eachindex(Hr_1)]
    @test all([dL_dHr ≈ dL_dHr_true for i in eachindex(dL_dHr)])
end
@testset "Band and k-point weights are checked against the data" begin
    conf = get_empty_config()
    set_value!(conf, "lr", "Optimizer", 0.1)
    @test Hamster.has_weight_tags(conf) == false
    set_value!(conf, "wE", "Optimizer", "1 2 3")
    @test Hamster.has_weight_tags(conf)
    @test_throws ErrorException Loss(4, 2, conf)
    @test Loss(3, 2, conf).wE == [1, 2, 3]

    conf = get_empty_config()
    set_value!(conf, "wk_3-5", "Optimizer", 2)
    @test Hamster.has_weight_tags(conf)
    @test_throws ErrorException Loss(3, 4, conf)
    @test Loss(3, 5, conf).wk == [1, 1, 2, 2, 2]

    # Weights that can not be applied are reported
    d1 = Hamster.EigData(rand(3, 5), rand(3, 5))
    d2 = Hamster.EigData(rand(3, 6), rand(3, 6))
    @test_logs (:warn, r"training structures differ") Hamster.weight_warning(Hamster.DataLoader([d1, d2], [d1]), 0, 0, false, conf)
    @test_logs Hamster.weight_warning(Hamster.DataLoader([d1], [d1]), 3, 5, false, conf)
    set_value!(conf, "val_weights", "Optimizer", true)
    set_value!(conf, "validate", "Optimizer", true)
    @test_logs (:warn, r"not used for validation") Hamster.weight_warning(Hamster.DataLoader([d1], [d2]), 3, 5, false, conf)
end

@testset "Weights of the eigenvalue data" begin
    y = rand(3, 4); ŷ = rand(3, 4); w = rand(3, 4); kp = rand(3, 4)
    data = Hamster.EigData(kp, ŷ, w)
    for n in (1, 2)
        loss = Loss(n)
        @test loss(y, data) ≈ sum(@. abs(y - ŷ)^n * w) / length(y)
        @test Hamster.backward(loss, y, data) ≈ FiniteDiff.finite_difference_gradient(y -> loss(y, data), y)
        @test loss(y, Hamster.EigData(kp, ŷ, ones(3, 4))) ≈ loss(y, ŷ)
        @test loss(y, Hamster.EigData(kp, ŷ)) == loss(y, ŷ)
        @test Hamster.backward(loss, y, Hamster.EigData(kp, ŷ, ones(3, 4))) ≈ Hamster.backward(loss, y, ŷ)
        unweighted = Hamster.without_data_weights(loss)
        @test unweighted(y, data) == loss(y, ŷ)
        @test Hamster.backward(unweighted, y, data) == Hamster.backward(loss, y, ŷ)

        wE = rand(3); wk = rand(4)
        loss_w = Loss(wE, wk, n)
        @test loss_w(y, data) ≈ wE' * (@. abs(y - ŷ)^n * w) * wk / (sum(wE) * sum(wk))
        @test Hamster.backward(loss_w, y, data) ≈ FiniteDiff.finite_difference_gradient(y -> loss_w(y, data), y)
    end

    conf = get_empty_config()
    set_value!(conf, "lr", "Optimizer", 0.1)
    optim = Hamster.GDOptimizer(0, 0, conf)
    @test optim.loss.data_weights && !optim.val_loss.data_weights
    set_value!(conf, "val_weights", "Optimizer", true)
    @test Hamster.GDOptimizer(0, 0, conf).val_loss.data_weights
end

@testset "Note on the weights of the eigenvalue data" begin
    conf = get_empty_config()
    with_w = Hamster.EigData(rand(3, 2), rand(2, 2), ones(2, 2))
    without_w = Hamster.EigData(rand(3, 2), rand(2, 2))
    @test Hamster.data_weight_note(Hamster.DataLoader([without_w], [without_w]), conf, write_output=false) == (false, false)
    @test Hamster.data_weight_note(Hamster.DataLoader([with_w, without_w], Hamster.EigData[]), conf, write_output=false) == (true, false)
    mktempdir() do dir
        cd(dir) do
            Hamster.data_weight_note(Hamster.DataLoader([with_w], [with_w]), conf)
            @test occursin("validation data: not used (val_weights = false)", read("hamster.out", String))
        end
    end
end

@testset "Energy offset in the loss" begin
    y = rand(4, 3)
    ŷ = rand(4, 3)
    wE = rand(4)
    wk = rand(3)

    # The offset tags: off by default, the other defaults as on the feature branch
    conf = get_empty_config()
    set_value!(conf, "loss", "Optimizer", "MAE")
    @test Hamster.get_offset(conf) == false
    @test Hamster.get_offset_mode(conf) == "system"
    @test Hamster.get_weighted_offset(conf) == true
    @test Hamster.get_onsite_shift(conf) == "none"
    set_value!(conf, "niter", "Optimizer", 7)
    @test Hamster.get_offset_step(conf) == 7
    l_default = Loss(4, 3, conf)
    @test !l_default.offset_flag && isempty(l_default.offsets)

    # With offset = false (default), the loss is exactly the loss without the offset feature
    l_plain = Loss(wE, wk, 1)
    l_conf = Loss(wE, wk, 1; offset_flag=false)
    @test Hamster.forward(l_conf, y, ŷ) == Hamster.forward(l_plain, y, ŷ)
    @test Hamster.backward(l_conf, y, ŷ) == Hamster.backward(l_plain, y, ŷ)
    @test Hamster.forward(l_default, y, ŷ) == Hamster.forward(Loss(ones(4), ones(3), 1), y, ŷ)

    # calc_offset: weighted with wE and wk, plain mean if weighted_offset = false or no weights
    l_w = Loss(wE, wk, 1)
    @test Hamster.offset_scalar(Hamster.calc_offset(l_w, ŷ, y)) ≈ 1/l_w.N * (l_w.wE' * (y - ŷ) * l_w.wk)
    l_u = Loss(wE, wk, 1; weighted_offset=false)
    @test Hamster.calc_offset(l_u, ŷ, y) ≈ mean(y - ŷ)
    l_empty = Loss(1; offset_flag=true, offset_mode="individual")
    @test Hamster.calc_offset(l_empty, ŷ, y) ≈ mean(y - ŷ)

    # decide_system: the offset key of a system per offset_mode
    @test Hamster.decide_system("CsPbBr3", "system") == "CsPbBr3"
    @test Hamster.decide_system("CsPbBr3_PC", "system") == "CsPbBr3"
    @test Hamster.decide_system("CsPbBr3", "one") == "one_system"
    @test Hamster.decide_system("CsPbBr3", "individual") == "individual"

    # offset_mode = individual: a constant shift of the reference eigenvalues costs nothing in the loss
    l_ind = Loss(wE, wk, 1; offset_flag=true, offset_mode="individual")
    for c in (0.0, 1.7, -2.3)
        @test Hamster.forward(l_ind, y, ŷ .+ c) ≈ Hamster.forward(l_ind, y, ŷ)
    end
    l_ind_u = Loss(wE, wk, 1; offset_flag=true, offset_mode="individual", weighted_offset=false)
    for c in (0.0, 1.7, -2.3)
        @test Hamster.forward(l_ind_u, y, ŷ .+ c) ≈ Hamster.forward(l_ind_u, y, ŷ)
    end
    # ... but only with offset = true: with offset_flag = false, offset_mode must not change the loss
    l_off_ind = Loss(wE, wk, 1; offset_mode="individual")
    @test !l_off_ind.offset_flag
    @test Hamster.forward(l_off_ind, y, ŷ) == Hamster.forward(l_plain, y, ŷ)
    @test Hamster.backward(l_off_ind, y, ŷ) == Hamster.backward(l_plain, y, ŷ)
    @test !(Hamster.forward(l_off_ind, y, ŷ .+ 1.7) ≈ Hamster.forward(l_off_ind, y, ŷ))

    # offset_mode = system / one: the stored per-system offset is subtracted
    l_sys = Loss(wE, wk, 1; offset_flag=true, offset_mode="system")
    l_sys.offsets["A"] = 0.5
    l_sys.offsets["B"] = -1.0
    @test Hamster.structure_offset(l_sys, "A") == 0.5
    @test Hamster.structure_offset(l_sys, "A_PC") == 0.5    # the PC shares the offset of its system
    @test Hamster.structure_offset(l_sys, "B") == -1.0
    @test Hamster.structure_offset(l_sys, "C") == 0.0       # no offset stored yet
    Δy = y - ŷ .- 0.5
    @test Hamster.forward(l_sys, y, ŷ; offset=Hamster.structure_offset(l_sys, "A")) ≈ 1/l_sys.N * (l_sys.wE' * abs.(Δy) * l_sys.wk)
    l_one = Loss(wE, wk, 1; offset_flag=true, offset_mode="one")
    l_one.offsets["one_system"] = 0.25
    @test Hamster.structure_offset(l_one, "anything") == 0.25
    @test Hamster.structure_offset(Loss(wE, wk, 1), "A") == 0.0   # offset_flag = false

    # The offset enters the loss of the data (EigData) as well
    data = Hamster.EigData(rand(3, 3), ŷ, ones(4, 3))
    @test Hamster.forward(l_ind, y, data) ≈ Hamster.forward(l_ind, y, ŷ)
    data_shifted = Hamster.EigData(data.kp, ŷ .+ 1.7, ones(4, 3))
    @test Hamster.forward(l_ind, y, data_shifted) ≈ Hamster.forward(l_ind, y, data)

    # Gradient with a (frozen, per-system) offset matches finite differences
    for n in (1, 2)
        l = Loss(wE, wk, n; offset_flag=true, offset_mode="system")
        o = 0.3
        @test Hamster.backward(l, y, ŷ; offset=o) ≈
              FiniteDiff.finite_difference_gradient(y -> Hamster.forward(l, y, ŷ; offset=o), y)
        @test Hamster.backward(l, y, data; offset=o) ≈
              FiniteDiff.finite_difference_gradient(y -> Hamster.forward(l, y, data; offset=o), y)
    end
    # With offset_mode = individual, the offset is refitted in forward but treated as a constant in backward:
    # for MSE (n = 2) the gradient is then still exact, for MAE it is an approximation
    l_ind2 = Loss(wE, wk, 2; offset_flag=true, offset_mode="individual")
    @test Hamster.backward(l_ind2, y, ŷ) ≈
          FiniteDiff.finite_difference_gradient(y -> Hamster.forward(l_ind2, y, ŷ), y) atol=1e-10

    # average_system_offsets: the per-system mean over all MPI ranks
    local_pairs = [("A", Float64(rank + 1)), ("B", 2.0 * (rank + 1))]
    avg = Hamster.average_system_offsets(local_pairs, comm, rank=rank)
    @test avg["A"] ≈ mean(Float64.(1:nranks))
    @test avg["B"] ≈ 2 * mean(Float64.(1:nranks))
end
