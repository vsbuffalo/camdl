//! `#[derive(Differentiate)]`: generates `Differentiable::diffables`, the list
//! of a likelihood's arguments that carry a gradient, including every field
//! unless it is marked skipped.
//!
//! The generated `diffables` returns `(field_name, &Diffable)` for every field
//! in declaration order, so a differentiable argument added to a likelihood
//! enters every consumer that iterates `diffables()` without a hand-written
//! change to any of them.
//!
//! `#[differentiate(skip)]` on a field excludes it: a θ-independent field such
//! as a Binomial or BetaBinomial `n`, which carries no gradient.
//!
//! A field that is not skipped and whose type is not `Diffable` is a compile
//! error, because the emitted `&self.f` cannot coerce to a `&Diffable` slot. A
//! new argument typed `Expr` where `Diffable` was meant is therefore refused at
//! compile time instead of being left out of the gradient. For that reason
//! `Expr` must not implement `Differentiable`.
//!
//! The derive is used only within the `ir` crate, where the likelihood structs
//! and the `Likelihood` enum are defined, so the generated impls name the
//! trait and type by `crate::` paths, resolved at the `ir` derive site.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{parse_macro_input, Data, DataEnum, DataStruct, DeriveInput, Fields};

#[proc_macro_derive(Differentiate, attributes(differentiate))]
pub fn derive_differentiate(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let ident = &input.ident;

    let body = match &input.data {
        Data::Struct(s) => match struct_body(s) {
            Ok(b) => b,
            Err(e) => return e.to_compile_error().into(),
        },
        Data::Enum(e) => match enum_body(ident, e) {
            Ok(b) => b,
            Err(e) => return e.to_compile_error().into(),
        },
        Data::Union(_) => {
            return syn::Error::new_spanned(ident, "Differentiate cannot be derived for unions")
                .to_compile_error()
                .into();
        }
    };

    quote! {
        impl crate::Differentiable for #ident {
            fn diffables(&self) -> ::std::vec::Vec<(&'static str, &crate::Diffable)> {
                #body
            }
        }
    }
    .into()
}

/// A struct folds every non-`skip` named field into a `(name, &self.field)` pair.
fn struct_body(s: &DataStruct) -> syn::Result<TokenStream2> {
    let named = match &s.fields {
        Fields::Named(named) => named,
        _ => {
            return Err(syn::Error::new_spanned(
                &s.fields,
                "Differentiate requires a struct with named fields",
            ))
        }
    };
    let pushes = named
        .named
        .iter()
        .filter(|f| !is_skip(&f.attrs))
        .map(|f| {
            let name = f.ident.as_ref().unwrap();
            quote! { __v.push((::core::stringify!(#name), &self.#name)); }
        });
    Ok(quote! {
        let mut __v = ::std::vec::Vec::new();
        #(#pushes)*
        __v
    })
}

/// An enum delegates to the single-field tuple payload of the active variant
/// (`Likelihood::NegBinomial(l) => l.diffables()`). Every variant gets an arm,
/// and a variant that is not a single-field tuple is a compile error.
fn enum_body(ident: &syn::Ident, data: &DataEnum) -> syn::Result<TokenStream2> {
    let arms = data
        .variants
        .iter()
        .map(|v| {
            let vname = &v.ident;
            match &v.fields {
                Fields::Unnamed(u) if u.unnamed.len() == 1 => Ok(quote! {
                    #ident::#vname(__inner) => crate::Differentiable::diffables(__inner),
                }),
                _ => Err(syn::Error::new_spanned(
                    v,
                    "Differentiate on an enum requires every variant to be a \
                     single-field tuple wrapping a Differentiable struct",
                )),
            }
        })
        .collect::<syn::Result<Vec<_>>>()?;
    Ok(quote! {
        match self {
            #(#arms)*
        }
    })
}

/// `true` if the field carries `#[differentiate(skip)]`.
fn is_skip(attrs: &[syn::Attribute]) -> bool {
    let mut found = false;
    for attr in attrs {
        if !attr.path().is_ident("differentiate") {
            continue;
        }
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                found = true;
            }
            Ok(())
        });
    }
    found
}
