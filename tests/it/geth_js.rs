//! Geth Js tracer tests

use crate::utils::deploy_contract;
use alloy_primitives::{address, hex, Address, Bytes};
use revm::{
    bytecode::Bytecode,
    context::TxEnv,
    context_interface::{ContextTr, TransactTo},
    database::CacheDB,
    database_interface::EmptyDB,
    inspector::InspectorEvmTr,
    primitives::hardfork::SpecId,
    state::AccountInfo,
    Context, InspectEvm, MainBuilder, MainContext,
};
use revm_inspectors::tracing::js::JsInspector;
use serde_json::json;

#[test]
fn test_geth_jstracer_bigint_compatibility() {
    let code = r#"{
        fault: function() {},
        result: function(ctx) {
            return {
                adjustedValue: ctx.value.add(bigInt('ff', 16)).subtract(1).toString(),
                valueType: typeof ctx.value.valueOf(),
                value: ctx.value.valueOf()
            };
        }
    }"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = Context::mainnet()
        .with_db(CacheDB::new(EmptyDB::default()))
        .build_mainnet()
        .with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            caller: Address::ZERO,
            gas_limit: 100_000,
            kind: TransactTo::Call(address!("0000000000000000000000000000000000001000")),
            ..Default::default()
        })
        .unwrap();
    assert!(res.result.is_success());

    let (context, insp) = evm.ctx_inspector();
    let result = insp.json_result(res, context.tx(), context.block(), context.db_ref()).unwrap();
    assert_eq!(result, json!({"adjustedValue": "254", "valueType": "number", "value": 0}));
}

#[test]
fn test_geth_jstracer_revert() {
    /*
    pragma solidity ^0.8.13;

    contract Foo {
        event Log(address indexed addr, uint256 value);

        function foo() external {
            emit Log(msg.sender, 0);
        }

        function bar() external {
            emit Log(msg.sender, 0);
            require(false, "barbarbar");
        }
    }
    */

    let code = hex!("608060405261023e806100115f395ff3fe608060405234801561000f575f80fd5b5060043610610034575f3560e01c8063c298557814610038578063febb0f7e14610042575b5f80fd5b61004061004c565b005b61004a61009c565b005b3373ffffffffffffffffffffffffffffffffffffffff167ff950957d2407bed19dc99b718b46b4ce6090c05589006dfb86fd22c34865b23e5f6040516100929190610177565b60405180910390a2565b3373ffffffffffffffffffffffffffffffffffffffff167ff950957d2407bed19dc99b718b46b4ce6090c05589006dfb86fd22c34865b23e5f6040516100e29190610177565b60405180910390a25f61012a576040517f08c379a0000000000000000000000000000000000000000000000000000000008152600401610121906101ea565b60405180910390fd5b565b5f819050919050565b5f819050919050565b5f819050919050565b5f61016161015c6101578461012c565b61013e565b610135565b9050919050565b61017181610147565b82525050565b5f60208201905061018a5f830184610168565b92915050565b5f82825260208201905092915050565b7f62617262617262617200000000000000000000000000000000000000000000005f82015250565b5f6101d4600983610190565b91506101df826101a0565b602082019050919050565b5f6020820190508181035f830152610201816101c8565b905091905056fea2646970667358221220e058dc2c4bd629d62405850cc8e08e6bfad0eea187260784445dfe8f3ee0bea564736f6c634300081a0033");
    let deployer = Address::ZERO;

    let mut evm = Context::mainnet()
        .with_db(CacheDB::new(EmptyDB::default()))
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .build_mainnet();

    let addr =
        deploy_contract(&mut evm, code.into(), deployer, SpecId::CANCUN).created_address().unwrap();

    let code = r#"
{
    fault: function() {},
    result: function(ctx) { return { error: !!ctx.error }; },
}"#;

    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = evm.with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            caller: deployer,
            gas_limit: 1000000,
            kind: TransactTo::Call(addr),
            data: hex!("c2985578").into(), // call foo
            nonce: 1,
            ..Default::default()
        })
        .unwrap();
    assert!(res.result.is_success());

    let (context, insp) = evm.ctx_inspector();
    let result = insp.json_result(res, context.tx(), context.block(), context.db_ref()).unwrap();

    // successful operation
    assert!(!result["error"].as_bool().unwrap());

    // test with reverted operation
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = evm.with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            caller: deployer,
            gas_limit: 1000000,
            kind: TransactTo::Call(addr),
            data: hex!("febb0f7e").into(), // call bar
            nonce: 1,
            ..Default::default()
        })
        .unwrap();
    assert!(!res.result.is_success());

    let (context, insp) = evm.ctx_inspector();
    let result = insp.json_result(res, context.tx(), context.block(), context.db_ref()).unwrap();

    // reverted operation
    assert!(result["error"].as_bool().unwrap());
}

// Fix issue https://github.com/paradigmxyz/reth/issues/13089
#[test]
fn test_geth_jstracer_proxy_contract() {
    /*

    contract Token {
        event Transfer(address indexed from, address indexed to, uint256 value);

        function transfer(address to, uint256 amount) public payable {
            emit Transfer(msg.sender, to, amount);
        }
    }

    contract Proxy {
        function transfer(address _contract, address _to, uint256 _amount) external payable {
            (bool success, bytes memory data) =
                _contract.delegatecall(abi.encodeWithSignature("transfer(address,uint256)", _to, _amount));
            require(success, "failed to delegatecall");
        }
    }
    */

    let token_code = hex!("6080604052348015600e575f80fd5b5060dd80601a5f395ff3fe608060405260043610601b575f3560e01c8063a9059cbb14601f575b5f80fd5b602e602a3660046074565b6030565b005b6040518181526001600160a01b0383169033907fddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef9060200160405180910390a35050565b5f80604083850312156084575f80fd5b82356001600160a01b03811681146099575f80fd5b94602093909301359350505056fea2646970667358221220d81408f997c5f148e7d6afc66ccc7cda17a38396925363f11993fa885b70729b64736f6c63430008190033");

    let proxy_code = hex!("6080604052348015600e575f80fd5b506101998061001c5f395ff3fe60806040526004361061001d575f3560e01c80631a69523014610021575b5f80fd5b61003461002f366004610120565b610036565b005b6040516104006024820152606560448201525f9081906001600160a01b0384169060640160408051601f198184030181529181526020820180516001600160e01b031663a9059cbb60e01b1790525161008f919061014d565b5f60405180830381855af49150503d805f81146100c7576040519150601f19603f3d011682016040523d82523d5f602084013e6100cc565b606091505b50915091508161011b5760405162461bcd60e51b815260206004820152601660248201527519985a5b1959081d1bc819195b1959d85d1958d85b1b60521b604482015260640160405180910390fd5b505050565b5f60208284031215610130575f80fd5b81356001600160a01b0381168114610146575f80fd5b9392505050565b5f82518060208501845e5f92019182525091905056fea2646970667358221220d7855999519e998c7bcef0432918ca2f5b00228a4058ba259260e327013226f764736f6c63430008190033");

    let deployer = address!("f077b491b355e64048ce21e3a6fc4751eeea77fa");

    let mut evm = Context::mainnet()
        .with_db(CacheDB::new(EmptyDB::default()))
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .build_mainnet();

    // Deploy Implementation(Token) contract
    let token_addr =
        deploy_contract(&mut evm, token_code.into(), Address::default(), SpecId::CANCUN)
            .created_address()
            .unwrap();

    // Deploy Proxy contract
    let proxy_addr = deploy_contract(&mut evm, proxy_code.into(), Address::ZERO, SpecId::CANCUN)
        .created_address()
        .unwrap();

    // Set input data for ProxyFactory.transfer(address)
    let mut input_data = hex!("1a695230").to_vec(); // keccak256("transfer(address)")[:4]
    input_data.extend_from_slice(&[0u8; 12]); // Pad with zeros
    input_data.extend_from_slice(token_addr.as_slice());
    println!("token {token_addr:?} proxy: {proxy_addr:?}");

    let code = r#"
{
    data: [],
    fault: function(log) {},
    step: function(log) {
        if (log.op.toString().match(/LOG/)) {
            const topic1 = log.stack.peek(2).toString(16);
            const caller = toHex(log.contract.getCaller());
            const token = toHex(log.contract.getAddress());
            if (topic1 === "ddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef") {
                this.data.push({ event: "Transfer", token, caller })
            }
        }
    },
    result: function() { return this.data; }
}"#;
    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();

    let mut evm = evm.with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            caller: deployer,
            gas_limit: 1000000,
            kind: TransactTo::Call(proxy_addr),
            data: input_data.into(),
            ..Default::default()
        })
        .unwrap();
    assert!(res.result.is_success());

    let (context, insp) = evm.ctx_inspector();
    let result = insp.json_result(res, context.tx(), context.block(), context.db_ref()).unwrap();
    assert_eq!(result, json!([{"event": "Transfer", "token": proxy_addr, "caller": deployer}]));
}

#[test]
fn test_geth_jstracer_create_exit_error() {
    let tracer = r#"{
        errors: [],
        fault: function() {},
        enter: function() {},
        exit: function(frame) { this.errors.push(frame.getError() || null); },
        result: function() { return this.errors; }
    }"#;
    let factory = address!("0000000000000000000000000000000000001000");

    for factory_code in
        [hex!("365f5f37365f5ff05000").as_slice(), hex!("365f5f375f365f5ff55000").as_slice()]
    {
        for (init_code, expected_error) in [
            (hex!("00").as_slice(), None),
            (hex!("5f5ffd").as_slice(), Some("execution reverted")),
            (hex!("5b5f56").as_slice(), Some("out of gas")),
            (hex!("fe").as_slice(), Some("invalid opcode: INVALID")),
        ] {
            let mut db = CacheDB::new(EmptyDB::default());
            db.insert_account_info(
                factory,
                AccountInfo::default()
                    .with_code(Bytecode::new_raw(Bytes::copy_from_slice(factory_code))),
            );
            let insp = JsInspector::new(tracer.to_string(), serde_json::Value::Null).unwrap();
            let mut evm = Context::mainnet()
                .with_db(db)
                .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
                .build_mainnet()
                .with_inspector(insp);
            let res = evm
                .inspect_tx(TxEnv {
                    caller: Address::ZERO,
                    gas_limit: 100_000,
                    kind: TransactTo::Call(factory),
                    data: Bytes::copy_from_slice(init_code),
                    ..Default::default()
                })
                .unwrap();
            assert!(res.result.is_success());

            let (context, insp) = evm.ctx_inspector();
            let result =
                insp.json_result(res, context.tx(), context.block(), context.db_ref()).unwrap();
            assert_eq!(result, json!([expected_error]));
        }
    }
}

/// A throw inside a hook must surface, not be swallowed into a bare revert that looks exactly
/// like the traced contract reverting. geth records the first hook error in `jsTracer.err` and
/// returns it from `GetResult()`; we mirror that.
#[test]
fn test_geth_jstracer_hook_error_is_reported() {
    let deployer = Address::ZERO;

    let mut evm = Context::mainnet()
        .with_db(CacheDB::new(EmptyDB::default()))
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .build_mainnet();

    // Deploys the runtime `6001600100` (PUSH1 1, PUSH1 1, STOP) - just enough opcodes for
    // `step` to run at least once.
    let deploy = hex!("64600160010060005260056000f3");
    let addr = deploy_contract(&mut evm, deploy.into(), deployer, SpecId::CANCUN)
        .created_address()
        .unwrap();

    let code = r#"
{
    fault: function() {},
    step: function() { throw new Error("boom"); },
    result: function() { return "unreachable"; }
}"#;

    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = evm.with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            caller: deployer,
            gas_limit: 1000000,
            kind: TransactTo::Call(addr),
            nonce: 1,
            ..Default::default()
        })
        .unwrap();

    let (context, insp) = evm.ctx_inspector();
    let err = insp
        .json_result(res, context.tx(), context.block(), context.db_ref())
        .expect_err("a throwing step hook must fail the trace");

    let msg = err.to_string();
    assert!(msg.contains("boom"), "error should carry the JS message, got: {msg}");
    assert!(msg.contains("step"), "error should name the failing hook, got: {msg}");
}

/// Reports what installing the `bigInt` environment costs per tracer instance, which
/// `debug_traceBlockByNumber` pays once per transaction. Run with
/// `cargo test --release --all-features -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark, run explicitly with --ignored"]
fn bench_bigint_install_cost() {
    use boa_engine::{Context, Source};
    use std::time::Instant;

    const N: u32 = 200;
    // The 5-line shim that stood in for the library before this change.
    const NATIVE_SHIM: &str = r#"
BigInt.prototype.toJSON = function() { return this.toString(); };
BigInt.prototype.equals = function(other) { return this == other; };
BigInt.prototype.toJSNumber = function() { return Number(this); };
BigInt.prototype.plus = function(other) { return this + BigInt(other); };
BigInt.prototype.minus = function(other) { return this - BigInt(other); };
"#;
    const BIG_INT_JS: &str = include_str!("../../src/tracing/js/bigint.js");
    const NOOP_TRACER: &str =
        "{ step: function() {}, fault: function() {}, result: function() { return {}; } }";

    fn time(label: &str, baseline: Option<f64>, mut f: impl FnMut()) -> f64 {
        for _ in 0..10 {
            f();
        }
        let start = Instant::now();
        for _ in 0..N {
            f();
        }
        let per = start.elapsed().as_secs_f64() * 1e6 / f64::from(N);
        match baseline {
            Some(b) => println!("{label:<34} {per:>8.1} us  ({:.2}x baseline)", per / b),
            None => println!("{label:<34} {per:>8.1} us  (baseline)"),
        }
        per
    }

    // A tracer that only counts opcodes - never touches a big integer, so the lazy
    // installation should never fire for it.
    const COUNTING_TRACER: &str = "{ count: 0, step: function() { this.count++; }, \
         fault: function() {}, result: function() { return this.count; } }";

    let base = time("Context::default()", None, || {
        let _ = Context::default();
    });

    println!("\n-- per JsInspector instance (one per traced transaction) --");
    time("native shim only (before change)", Some(base), || {
        let mut ctx = Context::default();
        ctx.eval(Source::from_bytes(NATIVE_SHIM)).unwrap();
    });
    time("lazy install, no bigInt use", Some(base), || {
        let _ = JsInspector::new(COUNTING_TRACER.to_string(), serde_json::Value::Null).unwrap();
    });
    time("lazy install, noop tracer", Some(base), || {
        let _ = JsInspector::new(NOOP_TRACER.to_string(), serde_json::Value::Null).unwrap();
    });

    println!("\n-- one-off cost when a tracer first touches bigInt --");
    time("eager install (what lazy defers)", Some(base), || {
        let mut ctx = Context::default();
        ctx.eval(Source::from_bytes(BIG_INT_JS)).unwrap();
        ctx.eval(Source::from_bytes(NATIVE_SHIM)).unwrap();
    });
    // Decomposition: the library builds a cache of 1999 small integers at load time. Trimming
    // it would break byte-identity with geth, so this only quantifies what that would buy.
    let trimmed = BIG_INT_JS.replace("i<1e3", "i<2");
    assert_ne!(trimmed, BIG_INT_JS, "init-loop pattern not found");
    time("  of which parse+compile", Some(base), || {
        let mut ctx = Context::default();
        ctx.eval(Source::from_bytes(trimmed.as_str())).unwrap();
    });
}

/// The `bigInt` global must take a radix and expose the canonical BigInteger.js arithmetic
/// names, as `prestate_tracer_legacy.js` does; reproduced rather than copied, as geth's
/// tracers are LGPL. A native `BigInt` throws on the hex literal below, ignoring the radix.
#[test]
fn test_geth_jstracer_bigint_radix_and_arithmetic() {
    let deployer = Address::ZERO;

    let evm = Context::mainnet()
        .with_db(CacheDB::new(EmptyDB::default()))
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .build_mainnet();

    let code = r#"
{
    fault: function() {},
    step: function() {},
    result: function() {
        var bal = bigInt("0de0b6b3a7640000", 16);
        return {
            radix:    bal.toString(),
            hex:      bal.toString(16),
            subtract: bal.subtract(1).toString(),
            add:      bal.add(1).toString(),
        };
    }
}"#;

    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = evm.with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            caller: deployer,
            gas_limit: 1000000,
            kind: TransactTo::Call(Address::ZERO),
            ..Default::default()
        })
        .unwrap();

    let (context, insp) = evm.ctx_inspector();
    let result = insp.json_result(res, context.tx(), context.block(), context.db_ref()).unwrap();

    assert_eq!(
        result,
        json!({
            "radix": "1000000000000000000",
            "hex": "de0b6b3a7640000",
            "subtract": "999999999999999999",
            "add": "1000000000000000001",
        })
    );
}

/// `.valueOf()` must yield a plain JS number, so it mixes with number literals and serializes
/// as a JSON number. Mirrors `4byte_tracer_legacy.js` (`memory.slice(inOff, inOff + 4)`) and
/// `call_tracer_legacy.js` (`outOff`/`outLen` as JSON numbers); reproduced, as both are LGPL.
#[test]
fn test_geth_jstracer_valueof_number_semantics() {
    // Same Token/Proxy pair as `test_geth_jstracer_proxy_contract`; the proxy performs a
    // DELEGATECALL, whose stack layout is gas, addr, memin, meminsz, memout, memoutsz.
    let token_code = hex!("6080604052348015600e575f80fd5b5060dd80601a5f395ff3fe608060405260043610601b575f3560e01c8063a9059cbb14601f575b5f80fd5b602e602a3660046074565b6030565b005b6040518181526001600160a01b0383169033907fddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef9060200160405180910390a35050565b5f80604083850312156084575f80fd5b82356001600160a01b03811681146099575f80fd5b94602093909301359350505056fea2646970667358221220d81408f997c5f148e7d6afc66ccc7cda17a38396925363f11993fa885b70729b64736f6c63430008190033");
    let proxy_code = hex!("6080604052348015600e575f80fd5b506101998061001c5f395ff3fe60806040526004361061001d575f3560e01c80631a69523014610021575b5f80fd5b61003461002f366004610120565b610036565b005b6040516104006024820152606560448201525f9081906001600160a01b0384169060640160408051601f198184030181529181526020820180516001600160e01b031663a9059cbb60e01b1790525161008f919061014d565b5f60405180830381855af49150503d805f81146100c7576040519150601f19603f3d011682016040523d82523d5f602084013e6100cc565b606091505b50915091508161011b5760405162461bcd60e51b815260206004820152601660248201527519985a5b1959081d1bc819195b1959d85d1958d85b1b60521b604482015260640160405180910390fd5b505050565b5f60208284031215610130575f80fd5b81356001600160a01b0381168114610146575f80fd5b9392505050565b5f82518060208501845e5f92019182525091905056fea2646970667358221220d7855999519e998c7bcef0432918ca2f5b00228a4058ba259260e327013226f764736f6c63430008190033");

    let deployer = address!("f077b491b355e64048ce21e3a6fc4751eeea77fa");

    let mut evm = Context::mainnet()
        .with_db(CacheDB::new(EmptyDB::default()))
        .modify_cfg_chained(|cfg| cfg.spec = SpecId::CANCUN)
        .build_mainnet();

    let token_addr =
        deploy_contract(&mut evm, token_code.into(), Address::default(), SpecId::CANCUN)
            .created_address()
            .unwrap();
    let proxy_addr = deploy_contract(&mut evm, proxy_code.into(), Address::ZERO, SpecId::CANCUN)
        .created_address()
        .unwrap();

    let mut input_data = hex!("1a695230").to_vec();
    input_data.extend_from_slice(&[0u8; 12]);
    input_data.extend_from_slice(token_addr.as_slice());

    let code = r#"
{
    selector: null,
    inOff: null,
    inSz: null,
    fault: function() {},
    step: function(log) {
        if (this.selector !== null) {
            return;
        }
        if (log.op.toString() === "DELEGATECALL") {
            var inOff = log.stack.peek(2).valueOf();
            var inSz  = log.stack.peek(3).valueOf();
            // Mixing the unwrapped value with a number literal must not throw.
            this.selector = toHex(log.memory.slice(inOff, inOff + 4));
            this.inOff = inOff;
            this.inSz = inSz;
        }
    },
    result: function() {
        return { selector: this.selector, inOff: this.inOff, inSz: this.inSz };
    }
}"#;

    let insp = JsInspector::new(code.to_string(), serde_json::Value::Null).unwrap();
    let mut evm = evm.with_inspector(insp);
    let res = evm
        .inspect_tx(TxEnv {
            caller: deployer,
            gas_limit: 1000000,
            kind: TransactTo::Call(proxy_addr),
            data: input_data.into(),
            ..Default::default()
        })
        .unwrap();
    // A throw inside `step` halts the interpreter with `Revert` (see `JsInspector::step`), so a
    // tracer that cannot do `inOff + 4` makes the traced transaction look like it reverted.
    assert!(
        res.result.is_success(),
        "tracer step threw, reverting the traced tx: {:?}",
        res.result
    );

    let (context, insp) = evm.ctx_inspector();
    let result = insp.json_result(res, context.tx(), context.block(), context.db_ref()).unwrap();

    // `transfer(address,uint256)` is what the proxy encodes before delegatecalling.
    assert_eq!(result["selector"], json!("0xa9059cbb"));
    // geth emits these as JSON numbers, not strings.
    assert!(result["inOff"].is_number(), "inOff should be a JSON number, got {}", result["inOff"]);
    assert!(result["inSz"].is_number(), "inSz should be a JSON number, got {}", result["inSz"]);
    assert_eq!(result["inSz"], json!(68));
}
