//! Proc-macro crate for axon (ADR-009).
//!
//! Three macro types:
//!   1. `#[derive(Validated)]`  — generate `validate()` from field attributes
//!   2. `#[inference_route]`    — attach route metadata to handler functions
//!   3. `schema!{}`             — emit a JSON Schema string at compile time

use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;
use syn::{parse_macro_input, spanned::Spanned, DeriveInput, Fields, Lit, Meta};

// ─────────────────────────────────────────────────────────────────────────────
// 1. #[derive(Validated)]
// ─────────────────────────────────────────────────────────────────────────────

/// Generates a `validate(&self) -> Result<(), ValidationError>` method.
///
/// Supported field attributes:
/// - `#[validate(min = N, max = N)]`        — numeric bounds (u32 / f32)
/// - `#[validate(min_len = N, max_len = N)]` — string length bounds
///
/// Example:
/// ```ignore
/// #[derive(Validated)]
/// struct Req {
///     #[validate(min = 1, max = 4096)]
///     pub max_tokens: u32,
///     #[validate(min = 0.0, max = 2.0)]
///     pub temperature: f32,
///     #[validate(min_len = 1, max_len = 32768)]
///     pub prompt: String,
/// }
/// ```
#[proc_macro_derive(Validated, attributes(validate))]
pub fn derive_validated(input: TokenStream) -> TokenStream {
    let ast = parse_macro_input!(input as DeriveInput);
    match impl_validated(&ast) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn impl_validated(ast: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let name = &ast.ident;

    let fields = match &ast.data {
        syn::Data::Struct(s) => &s.fields,
        _ => {
            return Err(syn::Error::new(
                ast.span(),
                "Validated can only be derived for structs",
            ))
        }
    };

    let named = match fields {
        Fields::Named(f) => &f.named,
        _ => {
            return Err(syn::Error::new(
                fields.span(),
                "Validated requires named fields",
            ))
        }
    };

    let mut checks = vec![];

    for field in named {
        let field_name = field.ident.as_ref().unwrap();
        let field_name_str = field_name.to_string();

        for attr in &field.attrs {
            if !attr.path().is_ident("validate") {
                continue;
            }

            let meta_list = attr.meta.require_list()?;
            let nested: Vec<Meta> = meta_list
                .parse_args_with(
                    syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated,
                )?
                .into_iter()
                .collect();

            let mut min_val: Option<proc_macro2::TokenStream> = None;
            let mut max_val: Option<proc_macro2::TokenStream> = None;
            let mut min_len: Option<proc_macro2::TokenStream> = None;
            let mut max_len: Option<proc_macro2::TokenStream> = None;

            for meta in nested {
                if let Meta::NameValue(nv) = meta {
                    let key = nv.path.get_ident().map(|i| i.to_string()).unwrap_or_default();
                    let val_ts = lit_to_tokens(&nv.value)?;
                    match key.as_str() {
                        "min" => min_val = Some(val_ts),
                        "max" => max_val = Some(val_ts),
                        "min_len" => min_len = Some(val_ts),
                        "max_len" => max_len = Some(val_ts),
                        other => {
                            return Err(syn::Error::new(
                                nv.path.span(),
                                format!("unknown validate key: {other}"),
                            ))
                        }
                    }
                }
            }

            if let Some(min) = &min_val {
                checks.push(quote! {
                    if self.#field_name < #min as _ {
                        return Err(format!(
                            "field '{}': value {:?} is below minimum {}",
                            #field_name_str, self.#field_name, #min
                        ));
                    }
                });
            }
            if let Some(max) = &max_val {
                checks.push(quote! {
                    if self.#field_name > #max as _ {
                        return Err(format!(
                            "field '{}': value {:?} exceeds maximum {}",
                            #field_name_str, self.#field_name, #max
                        ));
                    }
                });
            }
            if let Some(mn) = &min_len {
                checks.push(quote! {
                    if self.#field_name.len() < #mn as usize {
                        return Err(format!(
                            "field '{}': length {} is below minimum {}",
                            #field_name_str, self.#field_name.len(), #mn
                        ));
                    }
                });
            }
            if let Some(mx) = &max_len {
                checks.push(quote! {
                    if self.#field_name.len() > #mx as usize {
                        return Err(format!(
                            "field '{}': length {} exceeds maximum {}",
                            #field_name_str, self.#field_name.len(), #mx
                        ));
                    }
                });
            }
        }
    }

    Ok(quote! {
        impl #name {
            pub fn validate(&self) -> Result<(), String> {
                #(#checks)*
                Ok(())
            }
        }
    })
}

/// Convert a `syn::Expr` literal to a token stream we can emit directly.
fn lit_to_tokens(expr: &syn::Expr) -> syn::Result<proc_macro2::TokenStream> {
    match expr {
        syn::Expr::Lit(el) => match &el.lit {
            Lit::Int(i) => Ok(quote! { #i }),
            Lit::Float(f) => Ok(quote! { #f }),
            other => Err(syn::Error::new(
                other.span(),
                "validate attribute values must be integer or float literals",
            )),
        },
        syn::Expr::Unary(u) => {
            // Support negative literals like min = -1.0
            let op = &u.op;
            let inner = lit_to_tokens(&u.expr)?;
            Ok(quote! { #op #inner })
        }
        other => Err(syn::Error::new(
            other.span(),
            "validate attribute values must be literals",
        )),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. #[inference_route("/path", method = "METHOD")]
// ─────────────────────────────────────────────────────────────────────────────

/// Attribute macro that attaches route metadata to an async handler function.
///
/// Generates a sibling `const <HANDLER_NAME>_ROUTE: RouteInfo` alongside the function.
///
/// Example:
/// ```ignore
/// #[inference_route("/v1/generate", method = "POST")]
/// async fn generate_handler(...) -> impl IntoResponse { ... }
/// // generates:
/// pub const GENERATE_HANDLER_ROUTE: RouteInfo = RouteInfo { path: "/v1/generate", method: "POST" };
/// ```
#[proc_macro_attribute]
pub fn inference_route(args: TokenStream, item: TokenStream) -> TokenStream {
    let args2: proc_macro2::TokenStream = args.into();
    let _item2: proc_macro2::TokenStream = item.clone().into();

    // Parse the args as `"path"` or `"path", method = "METHOD"`.
    let args_parsed = match syn::parse2::<InferenceRouteArgs>(args2) {
        Ok(a) => a,
        Err(e) => return e.to_compile_error().into(),
    };

    let fn_item = parse_macro_input!(item as syn::ItemFn);
    let fn_name = &fn_item.sig.ident;
    let const_name = syn::Ident::new(
        &format!("{}_ROUTE", fn_name.to_string().to_uppercase()),
        Span::call_site(),
    );

    let path = &args_parsed.path;
    let method = &args_parsed.method;

    // Emit the handler function plus a `RouteInfo` constant alongside it.
    // RouteInfo is a simple struct — we emit a plain struct definition at the call site
    // so the macro crate doesn't need to export non-proc-macro items.
    let expanded = quote! {
        #fn_item

        #[allow(non_upper_case_globals)]
        pub const #const_name: (&'static str, &'static str) = (#path, #method);
    };

    expanded.into()
}

struct InferenceRouteArgs {
    path: syn::LitStr,
    method: syn::LitStr,
}

impl syn::parse::Parse for InferenceRouteArgs {
    fn parse(input: syn::parse::ParseStream) -> syn::Result<Self> {
        let path: syn::LitStr = input.parse()?;
        let method = if input.peek(syn::Token![,]) {
            let _: syn::Token![,] = input.parse()?;
            let _ident: syn::Ident = input.parse()?; // "method"
            let _: syn::Token![=] = input.parse()?;
            input.parse::<syn::LitStr>()?
        } else {
            syn::LitStr::new("GET", Span::call_site())
        };
        Ok(InferenceRouteArgs { path, method })
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. schema!{ TypeName }
// ─────────────────────────────────────────────────────────────────────────────

/// Function-like macro that emits a minimal JSON Schema string at compile time.
///
/// The generated schema is a structural placeholder — real schemars integration
/// would use `schemars::schema_for!`. This demonstrates the token stream mechanics.
///
/// Example:
/// ```ignore
/// const SCHEMA: &str = schema! { InferenceRequest };
/// ```
#[proc_macro]
pub fn schema(input: TokenStream) -> TokenStream {
    let type_name: syn::Ident = parse_macro_input!(input as syn::Ident);
    let type_str = type_name.to_string();
    let schema_str = format!(
        r#"{{"$schema":"https://json-schema.org/draft/2020-12/schema","title":"{}","type":"object"}}"#,
        type_str
    );
    quote! { #schema_str }.into()
}
