use super::*;

use alloy_primitives::{bytes, hex, Address};
use revm::{
    context::TxEnv,
    database::CacheDB,
    database_interface::EmptyDB,
    inspector::InspectorEvmTr,
    primitives::hardfork::SpecId,
    state::{AccountInfo, Bytecode},
    InspectEvm, MainBuilder, MainContext,
};
//use revm_inspector::{inspector_handler, InspectorContext, InspectorMainEvm};
use serde_json::json;

/// `SSTORE slot0 = 0`, then `op` (CALL or DELEGATECALL) to `target`, then `STOP`.
fn clear_then_call(op: u8, target: Address) -> Vec<u8> {
    let mut code = hex!("6000600055").to_vec();
    code.extend_from_slice(&hex!("6000600060006000"));
    if op == 0xf1 {
        code.extend_from_slice(&hex!("6000")); // value
    }
    code.push(0x73);
    code.extend_from_slice(target.as_slice());
    code.extend_from_slice(&hex!("61ffff"));
    code.push(op);
    code.push(0x00);
    code
}

// Helper function to run a trace and return the result
fn run_trace(code: &str, contract: Option<Bytes>, success: bool) -> serde_json::Value {
    run_trace_with_gas(code, contract, success, 1_000_000)
}

fn run_trace_with_gas(
    code: &str,
    contract: Option<Bytes>,
    success: bool,
    gas_limit: u64,
) -> serde_json::Value {
    try_run_trace(code, contract, Some(success), gas_limit).expect("tracer should not fail")
}

/// Like [`run_trace`], but surfaces a tracer failure instead of panicking on it.
fn try_run_trace(
    code: &str,
    contract: Option<Bytes>,
    success: Option<bool>,
    gas_limit: u64,
) -> Result<serde_json::Value, JsInspectorError> {
    let addr = Address::repeat_byte(0x01);
    let mut db = CacheDB::new(EmptyDB::default());

    // Insert the caller
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    // Insert the contract
    db.insert_account_info(
        addr,
        AccountInfo {
            code: Some(Bytecode::new_legacy(
                /* PUSH1 1, PUSH1 1, STOP */
                contract.unwrap_or_else(|| hex!("6001600100").into()),
            )),
            ..Default::default()
        },
    );

    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();

    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);

    let res = evm
        .inspect_tx(TxEnv {
            gas_price: 1024,
            gas_limit,
            gas_priority_fee: None,
            kind: TransactTo::Call(addr),
            ..Default::default()
        })
        .expect("pass without error");

    if let Some(success) = success {
        assert_eq!(res.result.is_success(), success);
    }
    let (ctx, inspector) = evm.ctx_inspector();
    inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref())
}

/// A throwing hook fails the trace but leaves the traced execution alone: the transaction
/// succeeds, spends the same gas and writes the same state as under a tracer that does not
/// throw. Halting it instead would hand block tracing the wrong state for the next
/// transaction, and the trace is an error either way.
#[test]
fn test_hook_failure_leaves_execution_unchanged() {
    let callee = Address::repeat_byte(0x02);
    // 0x01: CALL(gas, 0x02, 0, 0, 0, 0, 0), STOP. 0x02: SSTORE(0, 1), STOP.
    let caller = Bytes::from(
        [&hex!("6000600060006000600073")[..], callee.as_slice(), &hex!("5af100")[..]].concat(),
    );
    let run = |code: &str| {
        let mut db = CacheDB::new(EmptyDB::default());
        db.insert_account_info(
            Address::ZERO,
            AccountInfo { balance: U256::from(1e18), ..Default::default() },
        );
        db.insert_account_info(
            Address::repeat_byte(0x01),
            AccountInfo { code: Some(Bytecode::new_legacy(caller.clone())), ..Default::default() },
        );
        db.insert_account_info(
            callee,
            AccountInfo {
                code: Some(Bytecode::new_legacy(bytes!("600160005500"))),
                ..Default::default()
            },
        );
        let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
        let mut evm = revm::Context::mainnet()
            .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
            .with_db(db)
            .build_mainnet_with_inspector(insp);
        let res = evm
            .inspect_tx(TxEnv {
                gas_limit: 1_000_000,
                kind: TransactTo::Call(Address::repeat_byte(0x01)),
                ..Default::default()
            })
            .unwrap();
        let slot = res
            .state
            .get(&callee)
            .and_then(|acc| acc.storage.get(&U256::ZERO))
            .map(|s| s.present_value());
        (res.result.is_success(), res.result.tx_gas_used(), slot)
    };

    let quiet = run("{step:function(){},fault:function(){},result:function(){return 1}}");
    assert_eq!(quiet, (true, quiet.1, Some(U256::from(1))));
    for code in [
        "{step:function(){throw new Error('boom')},fault:function(){},result:function(){return 1}}",
        "{step:function(){},fault:function(){},enter:function(){throw new Error('boom')},\
         exit:function(){},result:function(){return 1}}",
        "{step:function(){},fault:function(){},enter:function(){},\
         exit:function(){throw new Error('boom')},result:function(){return 1}}",
    ] {
        assert_eq!(run(code), quiet, "{code}");
    }
}

/// Asserts that a throwing `step` hook fails the whole trace, naming the hook. geth does
/// the same: out-of-range accessors call `vm.Interrupt`, the error lands in
/// `jsTracer.err`, and `GetResult()` returns it rather than a partial trace.
fn assert_step_hook_fails(code: &str, contract: Option<Bytes>) {
    // Whether the transaction itself fails depends on whether the throw landed before the
    // frame ended, so only the trace outcome is asserted.
    let err = try_run_trace(code, contract, None, 1_000_000)
        .expect_err("a throwing step hook must fail the trace");
    let msg = err.to_string();
    assert!(msg.contains("step"), "error should name the failing hook, got: {msg}");
}

/// `ctx.gasPrice` is the effective gas price the sender pays per gas — base fee plus tip — as
/// a big integer. With base fee 300 and legacy gas price 1000 that is the full 1000, not the
/// 700 tip that go-ethereum has reported since its tx-context refactor (go-ethereum#30809).
#[test]
fn test_ctx_gas_price_is_effective_gas_price() {
    let addr = Address::repeat_byte(0x01);
    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    db.insert_account_info(
        addr,
        AccountInfo {
            code: Some(Bytecode::new_legacy(hex!("6001600100").into())),
            ..Default::default()
        },
    );

    let code = r#"{
        step: function() {},
        fault: function() {},
        result: function(ctx) {
            return { price: ctx.gasPrice.toString(), kind: typeof ctx.gasPrice };
        }
    }"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();

    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .modify_block_chained(|block| block.basefee = 300)
        .with_db(db)
        .build_mainnet_with_inspector(insp);

    let res = evm
        .inspect_tx(TxEnv {
            gas_price: 1000,
            gas_limit: 1_000_000,
            gas_priority_fee: None,
            kind: TransactTo::Call(addr),
            ..Default::default()
        })
        .expect("pass without error");

    let (ctx, inspector) = evm.ctx_inspector();
    let res = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();

    assert_eq!(res["price"], json!("1000"), "gasPrice must include the base fee");
    assert_eq!(res["kind"], json!("object"), "gasPrice must be a bigInt, not a JS number");
}

/// The lazily-defined `ctx` fields must be indistinguishable from ordinary properties:
/// geth assigns them directly, so reading one twice gives the same object and assigning
/// sticks.
#[test]
fn test_ctx_lazy_fields_behave_as_plain_properties() {
    let code = r#"{
        step: function() {},
        fault: function() {},
        result: function(ctx) {
            var same = ctx.value === ctx.value;
            ctx.value = 42;
            return { same: same, assigned: ctx.value, price: ctx.gasPrice === ctx.gasPrice };
        }
    }"#;
    let res = run_trace(code, None, true);
    assert_eq!(res["same"], json!(true), "reading twice must yield the same object");
    assert_eq!(res["assigned"], json!(42), "the field must be writable");
    assert_eq!(res["price"], json!(true), "gasPrice must memoize too");
}

/// The lazy `ctx` fields keep reading and taking assignments when the same expression
/// touches them again, as in a loop.
#[test]
fn test_ctx_lazy_fields_from_the_same_expression() {
    let code = r#"{fault: function() {},
        result: function(ctx) {
            var r = [];
            for (var i = 0; i < 2; i++) r.push(ctx.value.toString(), ctx.gasPrice.toString());
            for (var i = 0; i < 2; i++) { ctx.value = i; r.push(ctx.value) }
            return r;
        }}"#;
    assert_eq!(run_trace(code, None, true), json!(["0", "1024", "0", "1024", 0, 1]));
}

/// Assigning a lazy field before it was ever read keeps the assigned value, in sloppy and in
/// strict code, as it does for geth's plain properties.
#[test]
fn test_ctx_lazy_fields_take_an_assignment_before_any_read() {
    let code = r#"{fault: function() {},
        result: function(ctx) { ctx.value = 42; ctx.gasPrice = 7; return [ctx.value, ctx.gasPrice] }}"#;
    assert_eq!(run_trace(code, None, true), json!([42, 7]));
    let code = r#"{fault: function() {},
        result: function(ctx) { "use strict"; ctx.value = 42; return ctx.value }}"#;
    assert_eq!(run_trace(code, None, true), json!(42));
    // A frozen ctx still reads.
    let code = r#"{fault: function() {},
        result: function(ctx) { Object.freeze(ctx); return ctx.value.toString() }}"#;
    assert_eq!(run_trace(code, None, true), json!("0"));
}

/// The selfdestruct frame must describe the destruction, not the enclosing call.
///
/// geth emits `OnEnter(depth, SELFDESTRUCT, this, beneficiary, []byte{}, 0, balance)`, so
/// `getTo()` is the beneficiary. Reporting the enclosing frame misattributes the recipient.
#[test]
fn test_selfdestruct_frame_describes_the_destruction() {
    let contract_addr = Address::repeat_byte(0x01);
    let beneficiary = Address::repeat_byte(0x02);

    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    // PUSH20 <beneficiary>, SELFDESTRUCT
    let mut code = vec![0x73];
    code.extend_from_slice(beneficiary.as_slice());
    code.push(0xff);
    db.insert_account_info(
        contract_addr,
        AccountInfo {
            balance: U256::from(1234u64),
            code: Some(Bytecode::new_legacy(code.into())),
            ..Default::default()
        },
    );

    let code = r#"{
        frames: [],
        step: function() {},
        fault: function() {},
        enter: function(frame) {
            this.frames.push({
                type: frame.getType(),
                from: toHex(frame.getFrom()),
                to: toHex(frame.getTo()),
                value: frame.getValue().toString(),
                gas: frame.getGas(),
            });
        },
        exit: function() {},
        result: function() { return this.frames }
    }"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();

    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);

    let res = evm
        .inspect_tx(TxEnv {
            gas_limit: 1_000_000,
            kind: TransactTo::Call(contract_addr),
            ..Default::default()
        })
        .expect("pass without error");

    let (ctx, inspector) = evm.ctx_inspector();
    let res = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();

    assert_eq!(
        res,
        json!([{
            "type": "SELFDESTRUCT",
            "from": contract_addr,
            "to": beneficiary,
            "value": "1234",
            "gas": 0,
        }])
    );
}

/// A failed deployment must reach `exit()` carrying an error.
///
/// geth's `OnExit` reports errors for creates exactly as it does for calls; reporting
/// `undefined` would let a tracer book a reverted deployment as successful.
#[test]
fn test_create_end_reports_the_error() {
    // PUSH5 <init code>, PUSH1 0, MSTORE, PUSH1 5, PUSH1 27, PUSH1 0, CREATE, STOP.
    // MSTORE right-aligns the 5-byte word, so the init code starts at offset 27. The init
    // code itself is PUSH1 0, PUSH1 0, REVERT.
    let contract = hex!("6460006000fd6000526005601b6000f000");

    let code = r#"{
        results: [],
        step: function() {},
        fault: function() {},
        enter: function() {},
        exit: function(res) { this.results.push(res.getError()) },
        result: function() { return this.results }
    }"#;
    let res = run_trace(code, Some(contract.into()), true);
    assert_eq!(res, json!(["execution reverted"]));
}

/// `setup` must receive the config as JSON text, as go-ethereum passes it.
///
/// The documented idiom is `JSON.parse(config)`; handing over a parsed object instead
/// makes that throw, which breaks every configurable third-party tracer.
#[test]
fn test_setup_receives_json_text() {
    let code = r#"{
        seen: null,
        setup: function(config) {
            this.seen = { kind: typeof config, raw: config, foo: JSON.parse(config).foo };
        },
        step: function() {},
        fault: function() {},
        result: function() { return this.seen }
    }"#;
    let insp = JsInspector::new(code.to_string(), json!({"foo": 42})).unwrap();
    let mut evm = revm::Context::mainnet()
        .with_db(CacheDB::new(EmptyDB::default()))
        .build_mainnet_with_inspector(insp);
    let res = evm.inspect_tx(TxEnv { gas_limit: 1_000_000, ..Default::default() }).unwrap();
    let (ctx, inspector) = evm.ctx_inspector();
    let res = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();

    assert_eq!(res["kind"], json!("string"));
    assert_eq!(res["raw"], json!(r#"{"foo":42}"#));
    assert_eq!(res["foo"], json!(42));
}

/// An absent config reaches `setup` as `"{}"`, matching geth's default for a nil config.
#[test]
fn test_setup_receives_empty_object_by_default() {
    let code = r#"{
        seen: null,
        setup: function(config) { this.seen = config; },
        step: function() {},
        fault: function() {},
        result: function() { return this.seen }
    }"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = revm::Context::mainnet()
        .with_db(CacheDB::new(EmptyDB::default()))
        .build_mainnet_with_inspector(insp);
    let res = evm.inspect_tx(TxEnv { gas_limit: 1_000_000, ..Default::default() }).unwrap();
    let (ctx, inspector) = evm.ctx_inspector();
    let res = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();

    assert_eq!(res, json!("{}"));
}

/// `fault` must fire for errors raised while executing an instruction, not only reverts.
///
/// geth routes anything raised after it emits `OnOpcode` to `OnFault`; only stack
/// validation and gas metering, which happen earlier, go elsewhere.
#[test]
fn test_fault_fires_for_non_revert_execution_errors() {
    let code = r#"{
        faults: [],
        step: function() {},
        fault: function(log) { this.faults.push({ op: log.op.toString(), err: log.getError() }) },
        result: function() { return this.faults }
    }"#;

    // PUSH1 0xff, JUMP - an invalid jump destination.
    let res = run_trace(code, Some(hex!("60ff56").into()), false);
    assert_eq!(res, json!([{ "op": "JUMP", "err": "invalid jump destination" }]));

    // 0x0c is not a defined opcode.
    let res = run_trace(code, Some(hex!("0c").into()), false);
    assert_eq!(res, json!([{ "op": "opcode 0xc not defined", "err": "invalid opcode" }]));
}

/// `ctx.error` reports a stable phrase for a halting execution, not the halt reason's Rust
/// type name. `stack underflow` in particular used to fall through to the `Debug` output.
#[test]
fn test_ctx_error_is_a_stable_phrase() {
    let code = r#"{step:function(){},fault:function(){},result:function(ctx){return ctx.error}}"#;

    // PUSH1 0xff, JUMP - an invalid jump destination.
    assert_eq!(
        run_trace(code, Some(hex!("60ff56").into()), false),
        json!("invalid jump destination")
    );

    // ADD with an empty stack underflows.
    assert_eq!(run_trace(code, Some(hex!("01").into()), false), json!("stack underflow"));
}

/// Running out of gas is metered before geth emits `OnOpcode`, so it is not a fault.
#[test]
fn test_fault_skips_out_of_gas() {
    let code = r#"{
        faults: 0,
        step: function() {},
        fault: function() { this.faults++ },
        result: function() { return this.faults }
    }"#;
    // JUMPDEST, PUSH0, POP, PUSH1 0, JUMP - loops until the gas runs out.
    let res = run_trace_with_gas(code, Some(hex!("5b5f5060005600").into()), false, 100_000);
    assert_eq!(res, json!(0));
}

/// A tracer may define `fault` without `step`; geth delivers the hook either way.
#[test]
fn test_fault_fires_without_a_step_hook() {
    let code = r#"{
        seen: false,
        fault: function() { this.seen = true },
        result: function() { return this.seen }
    }"#;
    // PUSH1 0, PUSH1 0, REVERT
    let res = run_trace(code, Some(hex!("60006000fd").into()), false);
    assert_eq!(res, json!(true));
}

/// `ctx.intrinsicGas` and `ctx.time` have no go-ethereum counterpart: geth dropped them in
/// #26048 and #26291. They stay for the sake of scripts written against reth, which has
/// exposed both since its tracer was forked. `intrinsicGas` remains the unimplemented 0.
#[test]
fn test_ctx_keeps_fields_geth_dropped() {
    let code = r#"{
        step: function() {},
        fault: function() {},
        result: function(ctx) {
            return {
                gasType: typeof ctx.intrinsicGas,
                gasIsZero: ctx.intrinsicGas === 0,
                time: typeof ctx.time,
            };
        }
    }"#;
    let res = run_trace(code, None, true);
    assert_eq!(res, json!({ "gasType": "number", "gasIsZero": true, "time": "string" }));
}

/// `ctx.to` is the computed contract address even when the deployment failed.
///
/// geth reads it from the `OnEnter` callback, which carries the address regardless of the
/// outcome; deriving it only from a successful output leaves `null` behind.
#[test]
fn test_ctx_to_is_set_for_a_failed_creation() {
    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );

    let code = r#"{
        step: function() {},
        fault: function() {},
        result: function(ctx) { return { to: toHex(ctx.to), type: ctx.type } }
    }"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);

    let res = evm
        .inspect_tx(TxEnv {
            gas_limit: 1_000_000,
            kind: TransactTo::Create,
            // PUSH1 0, PUSH1 0, REVERT
            data: hex!("60006000fd").into(),
            ..Default::default()
        })
        .expect("pass without error");
    assert!(!res.result.is_success());

    let (ctx, inspector) = evm.ctx_inspector();
    let res = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();

    assert_eq!(res["type"], json!("CREATE"));
    assert_eq!(res["to"], json!(Address::ZERO.create(0)));
}

/// Every value `to_bigint` produces must carry the BigInteger.js API, not just the right
/// digits. Asserting `toString()` alone would pass just as well on a native `BigInt`,
/// whose `.add` does not exist, so each accessor is exercised through a chained call.
#[test]
fn test_to_bigint_results_are_chainable_everywhere() {
    let outer = Address::repeat_byte(0x01);
    let callee = Address::repeat_byte(0x02);

    // MSTORE 42 at offset 0, then DELEGATECALL the callee with gas 0xffff.
    let mut outer_code = hex!("602a6000526000600060006000").to_vec();
    outer_code.push(0x73); // PUSH20 <callee>
    outer_code.extend_from_slice(callee.as_slice());
    outer_code.extend_from_slice(&hex!("61fffff400")); // PUSH2 0xffff, DELEGATECALL, STOP

    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    db.insert_account_info(
        outer,
        AccountInfo { code: Some(Bytecode::new_legacy(outer_code.into())), ..Default::default() },
    );
    db.insert_account_info(
        callee,
        AccountInfo { code: Some(Bytecode::new_legacy(hex!("00").into())), ..Default::default() },
    );

    let code = r#"{
        stepSeen: null,
        enterSeen: null,
        fault: function() {},
        step: function(log) {
            if (this.stepSeen !== null || log.op.toString() !== "DELEGATECALL") {
                return;
            }
            this.stepSeen = {
                peek: log.stack.peek(0).add(1).toString(),
                getUint: log.memory.getUint(0).add(1).toString(),
                contractValue: log.contract.getValue().add(1).toString(),
            };
        },
        enter: function(frame) {
            this.enterSeen = frame.getValue().add(1).toString();
        },
        exit: function() {},
        result: function(ctx, db) {
            return {
                stack_peek: this.stepSeen.peek,
                memory_getUint: this.stepSeen.getUint,
                contract_getValue: this.stepSeen.contractValue,
                frame_getValue: this.enterSeen,
                ctx_value: ctx.value.add(1).toString(),
                ctx_gasPrice: ctx.gasPrice.add(1).toString(),
                db_getBalance: db.getBalance(ctx.to).add(1).toString(),
            };
        }
    }"#;

    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);

    let res = evm
        .inspect_tx(TxEnv {
            gas_price: 7,
            gas_limit: 1_000_000,
            kind: TransactTo::Call(outer),
            value: U256::from(777u64),
            ..Default::default()
        })
        .expect("pass without error");
    assert!(res.result.is_success());

    let (ctx, inspector) = evm.ctx_inspector();
    let result = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();

    assert_eq!(
        result,
        json!({
            // DELEGATECALL's topmost argument is the gas it forwards, 0xffff.
            "stack_peek": "65536",
            "memory_getUint": "43",
            "contract_getValue": "778",
            "frame_getValue": "778",
            "ctx_value": "778",
            // Base fee is zero, so the effective tip is the full gas price.
            "ctx_gasPrice": "8",
            // `outer` starts empty and receives the 777 wei the transaction carries.
            "db_getBalance": "778",
        })
    );
}

/// A delegate call inherits the parent's value; a static call transfers nothing.
///
/// geth reports the static call's value as `undefined`; zero is kept here instead, since it is
/// the truthful amount and scripts calling `getValue().toString()` on every frame keep working.
#[test]
fn test_frame_value_for_delegate_and_static_calls() {
    // Pushes the six arguments both opcodes take, then the opcode itself and STOP.
    fn caller_code(op: u8, callee: Address) -> Bytes {
        let mut code = hex!("6000600060006000").to_vec(); // retLen, retOff, argLen, argOff
        code.push(0x73); // PUSH20 <callee>
        code.extend_from_slice(callee.as_slice());
        code.extend_from_slice(&hex!("61ffff")); // PUSH2 gas
        code.push(op);
        code.push(0x00); // STOP
        code.into()
    }

    fn frame_value(op: u8) -> serde_json::Value {
        let outer = Address::repeat_byte(0x01);
        let callee = Address::repeat_byte(0x02);
        let mut db = CacheDB::new(EmptyDB::default());
        db.insert_account_info(
            Address::ZERO,
            AccountInfo { balance: U256::from(1e18), ..Default::default() },
        );
        db.insert_account_info(
            outer,
            AccountInfo {
                code: Some(Bytecode::new_legacy(caller_code(op, callee))),
                ..Default::default()
            },
        );
        db.insert_account_info(
            callee,
            AccountInfo {
                code: Some(Bytecode::new_legacy(hex!("00").into())),
                ..Default::default()
            },
        );

        let code = r#"{
            seen: null,
            step: function() {},
            fault: function() {},
            enter: function(frame) {
                var v = frame.getValue();
                this.seen = { kind: typeof v, value: v === undefined ? null : v.toString() };
            },
            exit: function() {},
            result: function() { return this.seen }
        }"#;
        let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
        let mut evm = revm::Context::mainnet()
            .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
            .with_db(db)
            .build_mainnet_with_inspector(insp);

        let res = evm
            .inspect_tx(TxEnv {
                gas_limit: 1_000_000,
                kind: TransactTo::Call(outer),
                value: U256::from(777u64),
                ..Default::default()
            })
            .expect("pass without error");
        assert!(res.result.is_success());

        let (ctx, inspector) = evm.ctx_inspector();
        inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap()
    }

    // DELEGATECALL keeps the 777 wei the outer call received.
    assert_eq!(frame_value(0xf4), json!({ "kind": "object", "value": "777" }));
    // STATICCALL transfers nothing, reported as zero.
    assert_eq!(frame_value(0xfa), json!({ "kind": "object", "value": "0" }));
}

/// Frame tracing needs both `enter` and `exit`, as geth requires.
#[test]
fn test_enter_and_exit_must_be_paired() {
    let only_enter = r#"{
        enter: function() {}, fault: function() {}, result: function() { return null }
    }"#;
    assert!(matches!(
        JsInspector::new(only_enter.to_string(), serde_json::Value::Null),
        Err(JsInspectorError::UnpairedEnterExit)
    ));

    let only_exit = r#"{
        exit: function() {}, fault: function() {}, result: function() { return null }
    }"#;
    assert!(matches!(
        JsInspector::new(only_exit.to_string(), serde_json::Value::Null),
        Err(JsInspectorError::UnpairedEnterExit)
    ));

    let both = r#"{
        enter: function() {}, exit: function() {},
        fault: function() {}, result: function() { return null }
    }"#;
    assert!(JsInspector::new(both.to_string(), serde_json::Value::Null).is_ok());
}

/// `isPrecompiled` is deliberately absent during `setup`, unlike in geth.
///
/// geth defines it up front and answers against an empty set, reporting every address as
/// not precompiled - an undetectable wrong answer. Failing loudly is preferred here.
#[test]
fn test_is_precompiled_absent_during_setup() {
    let probe = r#"{
        seen: null,
        setup: function() { this.seen = typeof isPrecompiled },
        step: function() {},
        fault: function() {},
        result: function() { return this.seen }
    }"#;
    // Feature-detecting the global stays safe: `typeof` does not throw on an undeclared name.
    assert_eq!(run_trace(probe, None, true), json!("undefined"));

    let call = r#"{
        setup: function() { isPrecompiled("0x0000000000000000000000000000000000000001") },
        step: function() {},
        fault: function() {},
        result: function() { return null }
    }"#;
    let err = JsInspector::new(call.to_string(), serde_json::Value::Null)
        // Discarded so that a failure prints the error, not the whole `Context`.
        .map(|_| ())
        .expect_err("calling isPrecompiled in setup must fail");
    assert!(
        matches!(err, JsInspectorError::SetupCallFailed(_)),
        "expected the setup call to fail, got: {err}"
    );
}

/// A `result` hook that returns nothing serializes as `null`, as geth's `json.Marshal` does.
#[test]
fn test_result_returning_undefined_is_null() {
    let code = r#"{
        step: function() {},
        fault: function() {},
        result: function() {}
    }"#;
    assert_eq!(run_trace(code, None, true), serde_json::Value::Null);
}

/// A structure `JSON.stringify` rejects reports why, rather than a generic failure.
#[test]
fn test_unserializable_result_reports_the_reason() {
    let code = r#"{
        step: function() {},
        fault: function() {},
        result: function() { var a = {}; a.self = a; return a }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000)
        .expect_err("a circular structure cannot be serialized");
    let msg = err.to_string();
    assert!(
        msg.contains("cyclic"),
        "error should name the cyclic reference rather than fail generically, got: {msg}"
    );
}

/// A hook failure must surface as [`JsInspectorError::JsError`], not a variant of its own.
///
/// Callers map this enum onto their own error types by matching the variant: reth's
/// `EthApiError` sends `JsError` to `InternalJsTracerError` and everything else to
/// `InvalidParams`. A runtime failure inside the tracer is the former, not the latter.
#[test]
fn test_hook_failure_is_reported_as_a_js_error() {
    let code = r#"{
        step: function() { throw new Error("boom"); },
        fault: function() {},
        result: function() { return null }
    }"#;
    let err = try_run_trace(code, None, None, 1_000_000)
        .expect_err("a throwing step hook must fail the trace");

    assert!(
        matches!(err, JsInspectorError::JsError(_)),
        "hook failures must stay in the JsError variant, got: {err:?}"
    );
    let msg = err.to_string();
    assert!(msg.starts_with("Error: boom    in server-side tracer function 'step'"), "{msg}");
    assert!(!msg.contains('\n'), "{msg}");
}

/// `result` and `setup` failures are reported like hook failures: one line, led by the
/// thrown error's own kind and naming the function, without Boa's multi-line backtrace.
#[test]
fn test_result_and_setup_failures_are_single_line() {
    let code = r#"{step: function() {}, fault: function() {},
        result: function() { while (true) {} }}"#;
    let err = try_run_trace(code, None, None, 1_000_000).expect_err("loop limit in result");
    assert!(matches!(err, JsInspectorError::JsError(_)), "got {err:?}");
    let msg = err.to_string();
    assert!(msg.starts_with("RangeError: "), "{msg}");
    assert!(msg.contains("in server-side tracer function 'result'"), "{msg}");
    assert!(!msg.contains('\n'), "{msg}");

    let code = r#"{setup: function() { null.x }, step: function() {}, fault: function() {},
        result: function() { return null }}"#;
    let err = JsInspector::new(code.to_string(), serde_json::Value::Null)
        .map(|_| ())
        .expect_err("a throwing setup must fail");
    assert!(matches!(err, JsInspectorError::SetupCallFailed(_)), "got {err:?}");
    let msg = err.to_string();
    assert!(msg.starts_with("failed to call setup(): TypeError: "), "{msg}");
    assert!(msg.contains("in server-side tracer function 'setup'"), "{msg}");
    assert!(!msg.contains('\n'), "{msg}");
}

/// A hook failure keeps the thrown error's own kind and drops Boa's backtrace, so the message
/// is a single line led by that kind, like go-ethereum's.
#[test]
fn test_hook_failure_message_keeps_the_error_kind() {
    let cases = [
        ("null.x", "TypeError: cannot convert 'null' or 'undefined' to object"),
        ("throw 'plain'", "Error: plain"),
    ];
    for (body, expected) in cases {
        let code = format!(
            "{{step: function() {{ {body}; }}, fault: function() {{}}, result: function() {{ return null }}}}"
        );
        let err = try_run_trace(&code, None, None, 1_000_000)
            .expect_err("a throwing step hook must fail the trace");
        let msg = err.to_string();
        let expected = format!("{expected}    in server-side tracer function 'step'");
        assert!(msg.starts_with(&expected), "for `{body}`: {msg}");
        assert!(!msg.contains('\n'), "for `{body}`: {msg}");
    }
}

#[test]
fn test_memory_access() {
    let code = r#"{
        depths: [],
        step: function(log) { this.depths.push(log.memory.slice(-1,-2)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    assert_step_hook_fails(code, None);
}

#[test]
fn test_stack_peek() {
    let code = r#"{
        depths: [],
        step: function(log) { this.depths.push(log.stack.peek(-1)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    assert_step_hook_fails(code, None);
}

#[test]
fn test_memory_get_uint() {
    let code = r#"{
        depths: [],
        step: function(log, db) { this.depths.push(log.memory.getUint(-64)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    assert_step_hook_fails(code, None);
}

/// `getUint` must reject an offset no conversion can make safe, and must not wrap.
///
/// `f64 as usize` saturates to `usize::MAX`, so an unchecked `offset + 32` wraps to 31 and
/// passes any bounds test against a memory of 31 bytes or more.
#[test]
fn test_memory_get_uint_rejects_saturating_offset() {
    let code = r#"{
        step: function(log) { if (log.op.toString() === 'STOP') { log.memory.getUint(1e30) } },
        fault: function() {},
        result: function() { return null; }
    }"#;
    let contract = hex!("60ff60005300"); // expands memory to 32 bytes before STOP
    assert_step_hook_fails(code, Some(contract.into()));
}

/// Every opcode that writes memory must show the tracer the bytes as they were *before*
/// the write. `step` records only the range about to be overwritten and `step_end` rebuilds
/// the rest from live memory, so an opcode missing from `memory_write_range` would serve
/// post-execution bytes instead, without any error.
#[test]
fn test_pre_execution_memory_for_writing_opcodes() {
    // Each program writes 0xaa into memory[0..32] first, then has the opcode under test
    // overwrite that word with zeros. The hook for that opcode must still report 0xaa.
    // RETURNDATACOPY has its own test below, it needs a preceding call to have return data.
    let programs: [(&str, &[u8]); 5] = [
        // PUSH1 0xbb, PUSH1 0, MSTORE
        ("MSTORE", &hex!("60aa60005260bb60005200")),
        // PUSH1 0xbb, PUSH1 0, MSTORE8
        ("MSTORE8", &hex!("60aa60005260bb60005300")),
        // PUSH1 32, PUSH1 0, PUSH1 0, CALLDATACOPY
        ("CALLDATACOPY", &hex!("60aa6000526020600060003700")),
        // PUSH1 32, PUSH1 0, PUSH1 0, CODECOPY
        ("CODECOPY", &hex!("60aa6000526020600060003900")),
        // PUSH1 32, PUSH1 32, PUSH1 0, MCOPY
        ("MCOPY", &hex!("60aa6000526020602060005e00")),
    ];

    for (op, program) in programs {
        let code = format!(
            r#"{{
                seen: null,
                fault: function() {{}},
                step: function(log) {{
                    if (this.seen === null && log.op.toString() === "{op}"
                        && log.memory.length() >= 32) {{
                        this.seen = log.memory.getUint(0).toString();
                    }}
                }},
                result: function() {{ return this.seen }}
            }}"#
        );
        let res = run_trace(&code, Some(Bytes::from(program.to_vec())), true);
        assert_eq!(res, json!("170"), "{op} must report the pre-execution 0xaa");
    }
}

/// `RETURNDATACOPY` needs a preceding call to have any return data, so it gets its own
/// program: a static call to the identity precompile echoes a marker back, and the copy
/// then overwrites a different marker already in memory.
#[test]
fn test_pre_execution_memory_for_returndatacopy() {
    // PUSH1 0xbb, PUSH1 32, MSTORE           memory[32..64] = 0xbb
    // PUSH1 0, PUSH1 0, PUSH1 32, PUSH1 32, PUSH1 4, PUSH2 0xffff, STATICCALL, POP
    //                                        identity(memory[32..64]) -> return data 0xbb
    // PUSH1 0xaa, PUSH1 0, MSTORE            memory[0..32] = 0xaa
    // PUSH1 32, PUSH1 0, PUSH1 0, RETURNDATACOPY, STOP
    //                                        overwrites memory[0..32] with 0xbb
    let program = hex!("60bb6020526000600060206020600461fffffa5060aa6000526020600060003e00");
    let code = r#"{
        seen: null,
        fault: function() {},
        step: function(log) {
            if (this.seen === null && log.op.toString() === "RETURNDATACOPY") {
                this.seen = log.memory.getUint(0).toString();
            }
        },
        result: function() { return this.seen }
    }"#;
    let res = run_trace(code, Some(Bytes::from(program.to_vec())), true);
    assert_eq!(res, json!("170"), "must report 0xaa, the byte before the copy");
}

/// `EXTCODECOPY` takes its destination from the second stack item, not the first.
#[test]
fn test_pre_execution_memory_for_extcodecopy() {
    // PUSH1 0xaa, PUSH1 0, MSTORE | PUSH1 32, PUSH1 0, PUSH1 0, ADDRESS, EXTCODECOPY, STOP
    let program = hex!("60aa600052602060006000303c00");
    let code = r#"{
        seen: null,
        fault: function() {},
        step: function(log) {
            if (this.seen === null && log.op.toString() === "EXTCODECOPY") {
                this.seen = log.memory.getUint(0).toString();
            }
        },
        result: function() { return this.seen }
    }"#;
    let res = run_trace(code, Some(Bytes::from(program.to_vec())), true);
    assert_eq!(res, json!("170"));
}

/// `getRefund()` reports the refund of the whole transaction, not of the active frame.
///
/// revm keeps the counter per frame and merges a child into its parent only when the child
/// returns successfully, so a frame in progress sees only its own refunds; go-ethereum keeps
/// one counter on the state and every frame reads the same running total.
#[test]
fn test_get_refund_is_transaction_wide() {
    // Clears a pre-set storage slot, which is what earns the refund.
    const CLEAR: [u8; 5] = hex!("6000600055");

    /// Runs `outer` calling `inner`, reporting the refund at each frame's last instruction.
    fn refunds(inner_reverts: bool) -> serde_json::Value {
        let outer_addr = Address::repeat_byte(0x01);
        let inner_addr = Address::repeat_byte(0x02);

        let mut outer = CLEAR.to_vec();
        // retLen, retOff, argLen, argOff, value, then the callee and the gas.
        outer.extend_from_slice(&hex!("60006000600060006000"));
        outer.push(0x73);
        outer.extend_from_slice(inner_addr.as_slice());
        outer.extend_from_slice(&hex!("61fffff15000")); // PUSH2 gas, CALL, POP, STOP

        let mut inner = CLEAR.to_vec();
        if inner_reverts {
            inner.extend_from_slice(&hex!("60006000fd")); // PUSH1 0, PUSH1 0, REVERT
        } else {
            inner.push(0x00); // STOP
        }

        let mut db = CacheDB::new(EmptyDB::default());
        db.insert_account_info(
            Address::ZERO,
            AccountInfo { balance: U256::from(1e18), ..Default::default() },
        );
        for (addr, code) in [(outer_addr, outer), (inner_addr, inner)] {
            db.insert_account_info(
                addr,
                AccountInfo { code: Some(Bytecode::new_legacy(code.into())), ..Default::default() },
            );
            db.insert_account_storage(addr, U256::ZERO, U256::from(1)).unwrap();
        }

        let code = r#"{
            seen: [],
            fault: function() {},
            step: function(log) {
                var op = log.op.toString();
                if (op === "STOP" || op === "REVERT") {
                    this.seen.push(log.getDepth() + ":" + log.getRefund());
                }
            },
            result: function() { return this.seen.join(" ") }
        }"#;
        let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
        let mut evm = revm::Context::mainnet()
            .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
            .with_db(db)
            .build_mainnet_with_inspector(insp);
        let res = evm
            .inspect_tx(TxEnv {
                gas_limit: 1_000_000,
                kind: TransactTo::Call(outer_addr),
                ..Default::default()
            })
            .unwrap();
        let (ctx, inspector) = evm.ctx_inspector();
        inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap()
    }

    // Each cleared slot is worth 4800 under Cancun. The inner frame must see both its own
    // refund and the outer one's, and the outer frame the merged total afterwards.
    assert_eq!(refunds(false), json!("2:9600 1:9600"));

    // A reverting child has its refund discarded: revm zeroes it and skips the merge, and
    // go-ethereum rolls the counter back through the journal. Either way the outer frame is
    // left with only its own 4800, while the child still saw the running total before it
    // failed.
    assert_eq!(refunds(true), json!("2:9600 1:4800"));
}

/// `getUint` reads 32 bytes as a number, as geth's `memoryObj.GetUint` does.
#[test]
fn test_memory_get_uint_returns_big_integer() {
    let code = r#"{
        res: null,
        step: function(log) {
            if (log.op.toString() === 'STOP') {
                var v = log.memory.getUint(0);
                this.res = { hex: v.toString(16), kind: typeof v };
            }
        },
        fault: function() {},
        result: function() { return this.res }
    }"#;
    let contract = hex!("60ff60005300"); // writes 0xff at offset 0
    let res = run_trace(code, Some(contract.into()), true);
    assert_eq!(res["kind"], json!("object"), "must be a bigInt, not a byte array");
    assert_eq!(
        res["hex"],
        json!("ff00000000000000000000000000000000000000000000000000000000000000")
    );
}

#[test]
fn test_memory_slice() {
    let code = r#"{
        res: [],
        step: function(log) {
            var op = log.op.toString();
            if (op === 'MSTORE8' || op === 'STOP') {
                this.res.push(log.memory.slice(0, 2))
            }
        },
        fault: function() {},
        result: function() { return this.res }
    }"#;
    let contract = hex!("60ff60005300"); // PUSH1, 0xff, PUSH1, 0x00, MSTORE8, STOP

    // At MSTORE8 the memory is still empty, so both bytes are padding. By STOP the store
    // has expanded it and written 0xff at offset 0.
    let res = run_trace(code, Some(contract.into()), true);
    // A Uint8Array serializes as an object keyed by index.
    assert_eq!(res, json!([{"0": 0, "1": 0}, {"0": 255, "1": 0}]));
}

/// An empty range is empty even at a negative offset, as in geth, which checks for it first.
#[test]
fn test_memory_slice_of_an_empty_negative_range() {
    let code = r#"{
        res: [],
        step: function(log) { this.res.push(log.memory.slice(-1, -1).length) },
        fault: function() {},
        result: function() { return this.res }
    }"#;
    assert_eq!(run_trace(code, None, true), json!([0, 0, 0]));
}

#[test]
fn test_memory_limit() {
    let code = r#"{
        res: [],
        step: function(log) { if (log.op.toString() === 'STOP') { this.res.push(log.memory.slice(5, 1025 * 1024)) } },
        fault: function() {},
        result: function() { return this.res }
    }"#;
    assert_step_hook_fails(code, None);
}

/// `getCost()` reports the cost of the instruction being stepped over.
///
/// The default contract is PUSH1, PUSH1, STOP, which costs 3, 3 and 0. Reporting the
/// previous instruction's cost instead would shift this to `[0, 3, 3]`.
#[test]
fn test_individual_opcode_costs() {
    let code = r#"{
        res: [],
        step: function(log) {
            this.res.push(log.getCost());
        },
        fault: function() {},
        result: function() { return this.res }
    }"#;
    let res = run_trace(code, None, true);

    assert_eq!(
        res.as_array().unwrap().iter().map(|v| v.as_u64().unwrap_or(0)).collect::<Vec<u64>>(),
        vec![3, 3, 0]
    );
}

/// `bigInt` keeps working when the same expression calls it again in a later step, as
/// geth's bundled `call_tracer_legacy.js` does once per returning CREATE or CALL.
#[test]
fn test_bigint_callable_again_from_the_same_expression() {
    let code = r#"{res: [],
        step: function() { this.res.push(bigInt(1).toString()) },
        fault: function() {},
        result: function() { return this.res }}"#;
    let res = run_trace(code, None, true);
    assert_eq!(res, json!(["1", "1", "1"]));
}

/// `getCost()` of CREATE and CREATE2 excludes the gas forwarded to the new frame. geth
/// charges the forwarded gas inside `opCreate`, after `OnOpcode`; revm charges it inside the
/// instruction, so the difference in remaining gas overstates the cost.
#[test]
fn test_create_cost_excludes_forwarded_gas() {
    let code = r#"{costs: [],
        step: function(log) {
            var op = log.op.toString();
            if (op == "CREATE" || op == "CREATE2") this.costs.push(log.getCost());
        },
        fault: function() {},
        result: function() { return this.costs }}"#;
    // PUSH1 0x20, PUSH1 0, PUSH1 0, CREATE, POP,
    // PUSH1 0, PUSH1 0x20, PUSH1 0, PUSH1 0, CREATE2, STOP.
    // CREATE: 32000 + 3 to expand memory by a word + 2 per initcode word.
    // CREATE2: 32000 + 2 per initcode word + 6 per hashed word; memory is already expanded.
    let res = run_trace(code, Some(bytes!("602060006000f0506000602060006000f500")), true);
    assert_eq!(res, json!([32005, 32008]));
}

#[test]
fn test_slice_builtin() {
    let code = r#"{
        res: [],
        step: function(log) {
            // Test slicing a hex string
            var hex = '0xdeadbeefcafe';
            this.res.push(toHex(slice(hex, 0, 2)));
            this.res.push(toHex(slice(hex, 2, 4)));
            this.res.push(toHex(slice(hex, 4, 6)));
            // Test slicing an array
            var arr = [0x01, 0x02, 0x03, 0x04, 0x05];
            this.res.push(toHex(slice(arr, 0, 3)));
            this.res.push(toHex(slice(arr, 1, 4)));
            // Test slicing a Uint8Array
            var uint8 = new Uint8Array([0xff, 0xee, 0xdd, 0xcc, 0xbb]);
            this.res.push(toHex(slice(uint8, 0, 2)));
            this.res.push(toHex(slice(uint8, 2, 5)));
        },
        fault: function() {},
        result: function() { return this.res }
    }"#;
    let res = run_trace(code, Some(bytes!("0x00")), true);
    assert_eq!(
        res,
        json!(["0xdead", "0xbeef", "0xcafe", "0x010203", "0x020304", "0xffee", "0xddccbb"])
    );
}

/// Runs a tracer whose inspector carries the given timeout, returning what `result()` reports.
fn run_trace_with_timeout(
    code: &str,
    timeout: Duration,
) -> Result<serde_json::Value, JsInspectorError> {
    // PUSH1 1, PUSH1 1, STOP — three steps, so the step hook runs.
    run_bytecode_with_timeout(code, hex!("6001600100").into(), 1_000_000, timeout).0
}

/// Like [`run_trace_with_timeout`] on the given bytecode, also returning the gas the
/// transaction used.
fn run_bytecode_with_timeout(
    code: &str,
    bytecode: Bytes,
    gas_limit: u64,
    timeout: Duration,
) -> (Result<serde_json::Value, JsInspectorError>, u64) {
    let addr = Address::repeat_byte(0x01);
    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    db.insert_account_info(
        addr,
        AccountInfo { code: Some(Bytecode::new_legacy(bytecode)), ..Default::default() },
    );

    let insp =
        JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap().with_timeout(timeout);
    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            gas_price: 1024,
            gas_limit,
            kind: TransactTo::Call(addr),
            ..Default::default()
        })
        .expect("pass without error");
    let gas_used = res.result.tx_gas_used();
    let (ctx, inspector) = evm.ctx_inspector();
    (inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()), gas_used)
}

/// Past the deadline the EVM stops too, as geth cancels it, whether or not the tracer has a
/// `step` hook: otherwise an endless loop runs on until it exhausts its gas.
#[test]
fn test_timeout_stops_the_evm() {
    // JUMPDEST, PUSH1 0, JUMP: loops until out of gas.
    let looping = bytes!("5b600056");
    for code in [
        r#"{step:function(){},fault:function(){},result:function(){return 1}}"#,
        r#"{fault:function(){},result:function(){return 1}}"#,
    ] {
        let (res, gas_used) =
            run_bytecode_with_timeout(code, looping.clone(), 1_000_000, Duration::ZERO);
        assert!(matches!(res, Err(JsInspectorError::Timeout)), "{code}: got {res:?}");
        assert!(gas_used < 22_000, "{code}: ran on to use {gas_used} gas");
    }
}

/// A hook that threw leaves the EVM running; the deadline must still stop it, here in a child
/// that loops forever, while the trace reports the hook's error.
#[test]
fn test_timeout_stops_the_evm_after_a_hook_error() {
    // The root calls itself with all its gas; the child (CALLER == ADDRESS) loops forever.
    let code = bytes!("33301460" "0f57" "5f5f5f5f5f" "305af100" "5b600f56");
    let tracer = r#"{step: function(log) { if (log.op.toString() == "CALL") throw new Error("boom") },
        fault: function() {}, result: function() { return 1 }}"#;
    let gas_limit = 30_000_000;
    let (res, gas_used) =
        run_bytecode_with_timeout(tracer, code, gas_limit, Duration::from_millis(50));
    let err = res.unwrap_err();
    assert!(err.to_string().starts_with("Error: boom"), "{err}");
    // The whole loop takes seconds; 50 ms of it uses a small fraction of the gas.
    assert!(gas_used < gas_limit / 2, "the child ran on to use {gas_used} gas");
}

#[test]
fn test_timeout_already_past_reports_execution_timeout() {
    let code = r#"{step:function(){},fault:function(){},result:function(){return 1}}"#;
    // A zero timeout is already past by the time the first step runs.
    let err = run_trace_with_timeout(code, Duration::ZERO).unwrap_err();
    assert!(matches!(err, JsInspectorError::Timeout), "got {err:?}");
    assert_eq!(err.to_string(), "execution timeout");
}

#[test]
fn test_generous_timeout_does_not_fire() {
    let code = r#"{step:function(){},fault:function(){},result:function(){return 1}}"#;
    let res = run_trace_with_timeout(code, Duration::from_secs(60)).unwrap();
    assert_eq!(res, json!(1));
}

/// `fuse` readies the inspector for the next transaction of a block, so the clock restarts.
#[test]
fn test_fuse_restarts_the_timeout() {
    let code = r#"{step:function(){},fault:function(){},result:function(){return 1}}"#;
    let mut insp = JsInspector::new(code.to_string(), serde_json::Value::Null)
        .unwrap()
        .with_timeout(Duration::ZERO);
    assert!(insp.deadline_exceeded());
    insp.timeout = Some(Duration::from_secs(60));
    insp.fuse().unwrap();
    assert!(!insp.timed_out);
    assert!(!insp.deadline_exceeded());
}

#[test]
fn test_timeout_is_carried_across_try_clone() {
    let code = r#"{step:function(){},fault:function(){},result:function(){return 1}}"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null)
        .unwrap()
        .with_timeout(Duration::from_secs(42));
    let cloned = insp.try_clone().unwrap();
    assert_eq!(cloned.timeout, Some(Duration::from_secs(42)));
    assert!(cloned.deadline.is_some());
}

/// Runs `outer` with slot 0 of every listed account preset to 1, returning one
/// `depth:op:refund` entry per step.
fn refund_steps(accounts: &[(Address, Vec<u8>)], outer: Address) -> Vec<String> {
    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    for (addr, code) in accounts {
        db.insert_account_info(
            *addr,
            AccountInfo {
                code: Some(Bytecode::new_legacy(code.clone().into())),
                ..Default::default()
            },
        );
        db.insert_account_storage(*addr, U256::ZERO, U256::from(1)).unwrap();
    }
    let code = r#"{r:[],step:function(log){this.r.push(log.getDepth()+':'+log.op.toString()+':'+log.getRefund())},fault:function(){},result:function(){return this.r}}"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            gas_limit: 1_000_000,
            kind: TransactTo::Call(outer),
            ..Default::default()
        })
        .expect("pass without error");
    let (ctx, inspector) = evm.ctx_inspector();
    serde_json::from_value(inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap())
        .unwrap()
}

#[test]
fn test_get_refund_includes_the_current_sstore() {
    // geth meters an SSTORE's refund with its dynamic gas, before `OnOpcode`, so the SSTORE
    // step already reports the counter including it.
    let (outer, inner) = (Address::repeat_byte(0xaa), Address::repeat_byte(0xbb));
    let steps = refund_steps(
        &[(outer, clear_then_call(0xf1, inner)), (inner, hex!("600060005500").to_vec())],
        outer,
    );
    assert!(steps.iter().any(|s| s == "1:SSTORE:4800"), "{steps:?}");
    assert!(steps.iter().any(|s| s == "2:SSTORE:9600"), "{steps:?}");
}

#[test]
fn test_get_refund_does_not_clamp_a_negative_frame_counter() {
    // The outer frame clears slot 0 (+4800), then a delegate call writes it back (-4800 +
    // 2800). The delegated frame's own counter is -2000, so the transaction-wide counter is
    // 2800; clamping the frame counter to zero before adding would report 4800.
    let (outer, restorer) = (Address::repeat_byte(0xaa), Address::repeat_byte(0xcc));
    let steps = refund_steps(
        &[(outer, clear_then_call(0xf4, restorer)), (restorer, hex!("600160005500").to_vec())],
        outer,
    );
    assert!(steps.iter().any(|s| s == "2:SSTORE:2800"), "{steps:?}");
    assert!(steps.iter().any(|s| s == "2:STOP:2800"), "{steps:?}");
    assert_eq!(steps.last().unwrap(), "1:STOP:2800", "{steps:?}");
}

/// `db.getState` reads a slot the transaction has already written as written, in a step and
/// in `result`, the way geth reads its live state rather than the committed one.
#[test]
fn test_get_state_sees_writes_of_the_transaction() {
    let code = r#"{seen: [],
        step: function(log, db) {
            if (log.op.toString() == "SLOAD")
                this.seen.push(toHex(db.getState(log.contract.getAddress(), toWord("0x00"))));
        },
        fault: function() {},
        result: function(ctx, db) {
            this.seen.push(toHex(db.getState(ctx.to, toWord("0x00"))));
            return this.seen;
        }}"#;
    // PUSH1 0x2a, PUSH1 0, SSTORE, PUSH1 0, SLOAD, STOP
    let res = run_trace(code, Some(bytes!("602a60005560005400")), true);
    let word = format!("0x{:064x}", 0x2a);
    assert_eq!(res, json!([word, word]));
}

/// In `result`, an account the transaction created and destroyed is gone, as geth's
/// `Finalise` deletes it before `GetResult`. A step inside the transaction still sees its
/// storage, as geth's live state does.
#[test]
fn test_result_db_drops_an_account_destroyed_in_the_transaction() {
    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    let code = r#"{seen: [],
        step: function(log, db) {
            if (log.op.toString() == "SELFDESTRUCT")
                this.seen.push(toHex(db.getState(log.contract.getAddress(), toWord("0x00"))));
        },
        fault: function() {},
        result: function(ctx, db) {
            this.seen.push(toHex(db.getState(ctx.to, toWord("0x00"))), db.getNonce(ctx.to),
                db.exists(ctx.to));
            return this.seen;
        }}"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);
    // Init code: PUSH1 0x2a, PUSH1 0, SSTORE, PUSH1 0xcc, SELFDESTRUCT
    let res = evm
        .inspect_tx(TxEnv {
            gas_limit: 1_000_000,
            kind: TransactTo::Create,
            data: bytes!("602a60005560ccff"),
            ..Default::default()
        })
        .expect("pass without error");
    assert!(res.result.is_success());
    let (ctx, inspector) = evm.ctx_inspector();
    let res = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();
    assert_eq!(res, json!([format!("0x{:064x}", 0x2a), format!("0x{:064x}", 0), 0, false]));
}

/// The `db` a step sees is the state before the instruction, as with geth's `OnOpcode`,
/// even though the hook only fires once the instruction has run.
#[test]
fn test_step_db_is_the_state_before_the_instruction() {
    let contract_addr = Address::repeat_byte(0x01);
    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    // PUSH1 0x2a, PUSH1 0, SSTORE, PUSH1 0, SLOAD, POP, PUSH1 0xcc, SELFDESTRUCT
    db.insert_account_info(
        contract_addr,
        AccountInfo {
            balance: U256::from(17),
            code: Some(Bytecode::new_legacy(bytes!("602a6000556000545060ccff"))),
            ..Default::default()
        },
    );
    db.insert_account_storage(contract_addr, U256::ZERO, U256::from(7)).unwrap();

    let code = r#"{seen: [],
        step: function(log, db) {
            var op = log.op.toString(), me = log.contract.getAddress();
            if (op == "SSTORE" || op == "SLOAD")
                this.seen.push(op + " " + db.getState(me, toWord("0x00"))[31]);
            if (op == "SELFDESTRUCT")
                this.seen.push(op + " " + db.getBalance(me) + " "
                    + db.getBalance(toAddress("0x00000000000000000000000000000000000000cc")));
        },
        fault: function() {},
        result: function() { return this.seen }}"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            gas_limit: 1_000_000,
            kind: TransactTo::Call(contract_addr),
            ..Default::default()
        })
        .expect("pass without error");
    let (ctx, inspector) = evm.ctx_inspector();
    let res = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();
    assert_eq!(res, json!(["SSTORE 7", "SLOAD 42", "SELFDESTRUCT 17 0"]));
}

/// `fault` sees the log its instruction's `step` saw, as geth's `OnFault` reuses the one from
/// `OnOpcode`: the operands are still on the stack, and the gas and cost are from before.
#[test]
fn test_fault_sees_the_step_log_of_its_instruction() {
    let code = r#"{faults: [], step: function() {},
        fault: function(log) {
            this.faults.push([log.op.toString(), log.getGas(), log.getCost(),
                log.stack.length(), log.stack.peek(0).toString(), log.getError()]);
        },
        result: function() { return this.faults }}"#;
    // PUSH1 0xff, JUMP: an invalid jump destination.
    let res = run_trace(code, Some(bytes!("60ff56")), false);
    assert_eq!(res, json!([["JUMP", 978997, 8, 1, "255", "invalid jump destination"]]));

    // Without a `step` hook there is no snapshot of the stack, but the gas is still the gas
    // before the instruction.
    let code = r#"{faults: [],
        fault: function(log) { this.faults.push([log.op.toString(), log.getGas()]) },
        result: function() { return this.faults }}"#;
    let res = run_trace(code, Some(bytes!("60ff56")), false);
    assert_eq!(res, json!([["JUMP", 978997]]));
}

/// An instruction rejected while metering hands its error to `step`, worded as geth words
/// it, and does not reach `fault`.
#[test]
fn test_step_reports_errors_raised_before_execution() {
    let code = r#"{errors: [], faults: 0,
        step: function(log) { var e = log.getError(); if (e) this.errors.push(e) },
        fault: function() { this.faults++ },
        result: function() { return [this.errors, this.faults] }}"#;
    // ADD on an empty stack.
    let res = run_trace(code, Some(bytes!("01")), false);
    assert_eq!(res, json!([["stack underflow (0 <=> 2)"], 0]));
    // 1025 PUSH0s: the last one overflows the stack.
    let res = run_trace(code, Some(vec![0x5f; 1025].into()), false);
    assert_eq!(res, json!([["stack limit reached 1024 (1023)"], 0]));
    // PUSH1 with only 2 gas left after the intrinsic cost.
    let res = run_trace_with_gas(code, Some(bytes!("6001")), false, 21_002);
    assert_eq!(res, json!([["out of gas"], 0]));
}

/// An instruction that cannot pay its static gas reports that gas as its cost, which with the
/// gas left says why it failed. The gas actually deducted is everything that was left, the
/// same as `log.getGas()`.
#[test]
fn test_cost_of_an_instruction_short_of_its_static_gas() {
    let code = r#"{costs: [],
        step: function(log) { this.costs.push([log.op.toString(), log.getGas(), log.getCost()]) },
        fault: function() {},
        result: function() { return this.costs }}"#;
    // PUSH1 with only 2 gas left after the intrinsic cost.
    let res = run_trace_with_gas(code, Some(bytes!("6001")), false, 21_002);
    assert_eq!(res, json!([["PUSH1", 2, 3]]));
}

/// An oversized CREATE initcode is rejected while metering: geth checks the size in the
/// dynamic gas function, before `OnOpcode`, and wraps the error in `ErrOutOfGas`. So `step`
/// gets the error and `fault` does not fire.
#[test]
fn test_step_reports_oversized_create_initcode() {
    let code = r#"{errors: [], faults: 0,
        step: function(log) { var e = log.getError(); if (e) this.errors.push(e) },
        fault: function() { this.faults++ },
        result: function(ctx) { return [this.errors, this.faults, ctx.error] }}"#;
    // PUSH2 0xc001, PUSH1 0, PUSH1 0, CREATE, STOP: 49153 bytes, one over the limit.
    let res = run_trace(code, Some(bytes!("61c00160006000f000")), false);
    // Upstream's phrase (see `oversized_initcode_is_reported_by_step`); geth's error also
    // carries an `out of gas: ` prefix and the sizes.
    let err = "max initcode size exceeded";
    assert_eq!(res, json!([[err], 0, err]));
}

/// An instruction that writes state inside a static call is rejected before it runs, so
/// `step` gets the error and `fault` does not fire. LOG and TSTORE are the exception: geth
/// checks them while executing, so they reach `fault` instead, as upstream's
/// `static_write_errors_follow_the_opcode_validation_stage` pins.
#[test]
fn test_step_reports_write_protection_in_a_static_call() {
    let code = r#"{errors: [], faults: 0,
        step: function(log) { var e = log.getError(); if (e) this.errors.push(log.op.toString() + ": " + e) },
        fault: function() { this.faults++ },
        result: function() { return [this.errors, this.faults] }}"#;
    let inner = Address::repeat_byte(0x02);
    let beneficiary = Address::repeat_byte(0x03);
    // 0x01: STATICCALL(gas, 0x02, 0, 0, 0, 0), STOP.
    let outer = [&hex!("600060006000600073")[..], inner.as_slice(), &hex!("5afa00")[..]].concat();
    let cases: [(&str, Vec<u8>); 7] = [
        ("SSTORE", hex!("600160005500").to_vec()),
        ("SELFDESTRUCT", [&[0x73][..], beneficiary.as_slice(), &[0xff]].concat()),
        (
            "CALL",
            [&hex!("6000600060006000600173")[..], beneficiary.as_slice(), &hex!("5af100")[..]]
                .concat(),
        ),
        ("CREATE", hex!("600060006000f000").to_vec()),
        ("CREATE2", hex!("6000600060006000f500").to_vec()),
        ("LOG0", hex!("60006000a000").to_vec()),
        ("TSTORE", hex!("600160005d00").to_vec()),
    ];
    for (op, bytecode) in cases {
        let mut db = CacheDB::new(EmptyDB::default());
        db.insert_account_info(
            Address::ZERO,
            AccountInfo { balance: U256::from(1e18), ..Default::default() },
        );
        for (address, code) in [(Address::repeat_byte(0x01), outer.clone()), (inner, bytecode)] {
            db.insert_account_info(
                address,
                AccountInfo {
                    balance: U256::from(10),
                    code: Some(Bytecode::new_legacy(code.into())),
                    ..Default::default()
                },
            );
        }
        let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
        let mut evm = revm::Context::mainnet()
            .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
            .with_db(db)
            .build_mainnet_with_inspector(insp);
        let res = evm
            .inspect_tx(TxEnv {
                gas_limit: 1_000_000,
                kind: TransactTo::Call(Address::repeat_byte(0x01)),
                ..Default::default()
            })
            .unwrap();
        let (ctx, inspector) = evm.ctx_inspector();
        let res = inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap();
        let expected = if matches!(op, "LOG0" | "TSTORE") {
            json!([[], 1])
        } else {
            json!([[format!("{op}: write protection")], 0])
        };
        assert_eq!(res, expected, "{op}");
    }
}

/// Plain function recursion within the limit succeeds.
#[test]
fn test_function_recursion_within_limit_succeeds() {
    let code = r#"{step: function() {}, fault: function() {},
        result: function() { function f(n) { return n ? 1 + f(n - 1) : 0 } return f(100) }}"#;
    let res = try_run_trace(code, None, None, 1_000_000).expect("recursion within limit");
    assert_eq!(res, serde_json::json!(100));
}

#[test]
fn test_accessor_recursion_limit() {
    // A recursive getter or setter recurses through native frames; the recursion limit must
    // trip before the native stack overflows, which would abort the process. Run on the 2 MiB
    // stack reth traces on; a debug frame is larger than a release one, so passing here leaves
    // margin in production.
    //
    // (Boa 0.21 cannot throw a runtime-limit error raised inside promise `.return()` thenable
    // machinery - it panics converting it to a JS value - so that exotic case, covered by
    // upstream #548 on Boa 0.22, is left out here.)
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            for setup in [
                "const obj = {get x() {return this.x;}}; obj.x;",
                "const obj = {get x() {return JSON.stringify(this);}}; obj.x;",
                "const obj = {set x(value) {this.x = value;}}; obj.x = 1;",
            ] {
                let code = format!(
                    "{{setup: function() {{{setup}}}, fault: function() {{}}, result: function() {{}}}}"
                );
                let error = JsInspector::new(code, serde_json::Value::Null).unwrap_err();
                let JsInspectorError::SetupCallFailed(error) = error else {
                    panic!("unexpected error: {error}");
                };
                assert!(
                    matches!(
                        error.as_engine(),
                        Some(boa_engine::error::EngineError::RuntimeLimit(_))
                    ),
                    "{error}"
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn test_memory_get_uint_rejects_nan_offset() {
    let code = r#"{
        depths: [],
        step: function(log, db) { this.depths.push(log.memory.getUint(NaN)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000).unwrap_err().to_string();
    assert!(err.contains("invalid memory offset: NaN"), "{err}");
}

#[test]
fn test_memory_get_uint_rejects_non_finite_offset() {
    let code = r#"{
        depths: [],
        step: function(log, db) { this.depths.push(log.memory.getUint(Infinity)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000).unwrap_err().to_string();
    assert!(err.contains("invalid memory offset: inf"), "{err}");
}

#[test]
fn test_memory_slice_rejects_bigint_index_overflow() {
    let code = r#"{
        depths: [],
        step: function(log) { this.depths.push(log.memory.slice(0, 340282366920938463463374607431768211455n)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000).unwrap_err().to_string();
    assert!(err.contains("invalid memory end: 340282366920938463463374607431768211455"), "{err}");
}

#[test]
fn test_memory_slice_rejects_non_finite_end() {
    let code = r#"{
        depths: [],
        step: function(log) { this.depths.push(log.memory.slice(0, Infinity)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000).unwrap_err().to_string();
    assert!(err.contains("invalid memory end: inf"), "{err}");
}

#[test]
fn test_memory_slice_rejects_non_finite_indexes() {
    let code = r#"{
        depths: [],
        step: function(log) { this.depths.push(log.memory.slice(Infinity, NaN)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000).unwrap_err().to_string();
    assert!(err.contains("invalid memory start: inf"), "{err}");
}

#[test]
fn test_stack_peek_infinity() {
    let code = r#"{
        depths: [],
        step: function(log) { this.depths.push(log.stack.peek(Infinity)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000).unwrap_err().to_string();
    assert!(err.contains("tracer accessed out of bound stack: size 0, index inf"), "{err}");
}

#[test]
fn test_stack_peek_nan() {
    let code = r#"{
        depths: [],
        step: function(log) { this.depths.push(log.stack.peek(NaN)); },
        fault: function() {},
        result: function() { return this.depths; }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000).unwrap_err().to_string();
    assert!(err.contains("tracer accessed out of bound stack: size 0, index NaN"), "{err}");
}

/// A NaN end is rejected outright. Converted as is, it would become 0 and `0 - start` would
/// underflow.
#[test]
fn test_memory_slice_rejects_nan_end() {
    let code = r#"{
        step: function(log) { log.memory.slice(5, NaN); },
        fault: function() {},
        result: function() { return 1; }
    }"#;
    let err = try_run_trace(code, None, Some(true), 1_000_000).unwrap_err().to_string();
    assert!(err.contains("invalid memory end: NaN"), "{err}");
}

/// Back in the caller after a call, `log.memory` is the caller's memory, not what the callee
/// last left in it, however the callee ended.
#[test]
fn test_memory_after_a_call_is_the_callers() {
    let callee = Address::repeat_byte(0x02);
    // 0x01: MSTORE(0, 1), CALL(gas, 0x02, 0, 0, 0, 0, 0), STOP. Memory is 32 bytes.
    let caller = [
        &hex!("600160005260006000600060006000")[..],
        &[0x73],
        callee.as_slice(),
        &hex!("5af100")[..],
    ]
    .concat();
    // 0x02: MSTORE(0x40, 1), STOP. Memory is 96 bytes.
    let mut db = CacheDB::new(EmptyDB::default());
    db.insert_account_info(
        Address::ZERO,
        AccountInfo { balance: U256::from(1e18), ..Default::default() },
    );
    for (addr, code) in
        [(Address::repeat_byte(0x01), caller), (callee, hex!("6001604052").to_vec())]
    {
        db.insert_account_info(
            addr,
            AccountInfo {
                code: Some(Bytecode::new_legacy([&code[..], &[0x00]].concat().into())),
                ..Default::default()
            },
        );
    }
    let code = r#"{r:[],step:function(log){this.r.push(log.getDepth()+':'+log.op.toString()+':'+log.memory.length())},fault:function(){},result:function(){return this.r}}"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = revm::Context::mainnet()
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .with_db(db)
        .build_mainnet_with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            gas_limit: 1_000_000,
            kind: TransactTo::Call(Address::repeat_byte(0x01)),
            ..Default::default()
        })
        .expect("pass without error");
    let (ctx, inspector) = evm.ctx_inspector();
    let steps: Vec<String> = serde_json::from_value(
        inspector.json_result(res, ctx.tx(), ctx.block(), ctx.db_ref()).unwrap(),
    )
    .unwrap();
    assert_eq!(steps.iter().rev().take(2).collect::<Vec<_>>(), ["1:STOP:32", "2:STOP:96"]);
}
