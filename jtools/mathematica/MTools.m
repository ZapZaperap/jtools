(* ::Package:: *)

BeginPackage["MTools`"] 

LiouvilleDissipator::usage="";
LiouvilleCommutator::usage="";
ApplyLiouvilleDissipator::usage="";
ApplyLiouvilleDissipatorAdj::usage="";

Commutator::usage="";

pauliList::usage="";
spmList::usage="";
pauliBasis::usage="";
spmBasis::usage="";

\[Sigma]x::usage="";
\[Sigma]y::usage="";
\[Sigma]z::usage="";
\[Sigma]p::usage="";
\[Sigma]m::usage="";
\[Sigma]0::usage="";

GellMann::usage="";
CheckSUN::usage="";

CovarianceMatrix::usage="";

MyBlockDiagonalMatrix::usage=="";

TensorProductGStyle::usage="";

ReshuffleTensorGStyle::usage="Reshuffles tensor dimensions to be in 'g-style' i.e. 'global', i.e. (a1,a2,b1,b2)->(a1,b1,a2,b2)";
ReshuffleTensorLStyle::usage="Reshuffles tensor dimensions to be in 'l-style' i.e. 'local', i.e. (a1,b1,a2,b2)->(a1,a2,b1,b2)";

PTraceGStyle::usage="";
PTraceLStyle::usage="";

TensorUnflattenGStyle::usage="Flatten a 'g-style' tensor";
TensorFlattenGStyle::usage="Unflatten a tensor into 'G-style' form";
TensorFlattenLStyle::usage="Unflatten a tensor into 'L-style' form";

GlobalizeOp::usage="Globalize an operator into 'g-style'";
PermuteOpLStyle::usage="";
PermuteOpGStyle::usage="";
RotateOpLStyle::usage="";
RotateOpGStyle::usage="";
GlobalizeAndRotateOp::usage="";

GeneratePaulis::usage="";

vPrint::usage="";
Begin["`Private`"]

vPrint[x_,v_]:=If[v,Print@@x];


(* ::Section:: *)
(*Superoperator stuff*)


(* ::Input::Initialization:: *)
(*LiouvilleDissipator: Returns the superoperator matrix representation of A\[Bullet]B^\[Dagger]-1/2{B^\[Dagger]A,\[Bullet]}*)
LiouvilleDissipator[A_,B_]:=KroneckerProduct[A,Transpose[ConjugateTranspose[B]]]-1/2*(KroneckerProduct[ConjugateTranspose[B] . A,IdentityMatrix[Dimensions[A][[1]]]]+KroneckerProduct[IdentityMatrix[Dimensions[A][[1]]],Transpose[ConjugateTranspose[B] . A]]);

(*LiouvilleCommutator: Returns the superoperator matrix representation of A\[Bullet] - \[Bullet]A *)
LiouvilleCommutator[A_]:=KroneckerProduct[A,IdentityMatrix[Dimensions[A][[1]]]]-KroneckerProduct[IdentityMatrix[Dimensions[A][[1]]],Transpose[A]];

Clear[ApplyLiouvilleDissipator]
ApplyLiouvilleDissipator[A_,B_,\[Rho]_]:=A . \[Rho] . B-1/2*(B . A . \[Rho]+\[Rho] . B . A);
ApplyLiouvilleDissipator[A_,\[Rho]_]:=A . \[Rho] . ConjugateTranspose[A]-1/2*(ConjugateTranspose[A] . A . \[Rho]+\[Rho] . ConjugateTranspose[A] . A);

ApplyLiouvilleDissipatorAdj[A_,B_,\[Rho]_]:=B . \[Rho] . A-1/2*(B . A . \[Rho]+\[Rho] . B . A);
ApplyLiouvilleDissipatorAdj[A_,\[Rho]_]:= ConjugateTranspose[A] . \[Rho] . A-1/2*(ConjugateTranspose[A] . A . \[Rho]+\[Rho] . ConjugateTranspose[A] . A);


(* ::Section:: *)
(*Pauli matrices stuff*)


(* ::Input::Initialization:: *)
Commutator[A_,B_]:=A . B-B . A;

pauliList=PauliMatrix/@Range[4];
{\[Sigma]x,\[Sigma]y,\[Sigma]z,\[Sigma]0}=pauliList;
{\[Sigma]p,\[Sigma]m}={\[Sigma]x+I*\[Sigma]y,\[Sigma]x-I*\[Sigma]y}/2;

spmList={\[Sigma]p,\[Sigma]m,\[Sigma]z,\[Sigma]0};
pauliBasis=Flatten/@pauliList//Transpose;
spmBasis=Flatten/@spmList//Transpose;


(* ::Input::Initialization:: *)
GellMann[n_]:=GellMann[n]=Flatten[Table[(*Symmetric case*)SparseArray[{{j,k}->1,{k,j}->1},{n,n}],{k,2,n},{j,1,k-1}],1]~Join~Flatten[Table[(*Antisymmetric case*)SparseArray[{{j,k}->-I,{k,j}->+I},{n,n}],{k,2,n},{j,1,k-1}],1]~Join~Table[(*Diagonal case*)Sqrt[2/l/(l+1)] SparseArray[Table[{j,j}->1,{j,1,l}]~Join~{{l+1,l+1}->-l},{n,n}],{l,1,n-1}];
CheckSUN[basisList_]:=Module[{traceLessQ,hermitianQ,orthogonalQ},
traceLessQ=And@@Table[Tr[x]==0,{x,basisList}];
hermitianQ=And@@Table[HermitianMatrixQ[x],{x,basisList}];
orthogonalQ=Table[Tr[x . y],{x,basisList},{y,basisList}]/2;
orthogonalQ=orthogonalQ==IdentityMatrix[Length[basisList]];
Return[And@@{traceLessQ,hermitianQ,orthogonalQ}]
]


Clear[CovarianceMatrix]
CovarianceMatrix[\[Rho]_,ops_,OptionsPattern[{"symmetrized"->True}]]:=Module[{out},
out=If[OptionValue["symmetrized"],
Table[1/2*(Tr[op1 . op2 . \[Rho]]+Tr[op2 . op1 . \[Rho]])-Tr[op1 . \[Rho]]*Tr[op2 . \[Rho]],{op1,ops},{op2,ops}],
Table[Tr[op1 . op2 . \[Rho]]-Tr[op1 . \[Rho]]*Tr[op2 . \[Rho]],{op1,ops},{op2,ops}]
];
Return[out];
];


(* ::Section:: *)
(*TensorStuff*)


(* ::Text:: *)
(*The TensorProduct method in Mathematica of two matrices with dimensions (a1,a2), (b1,b2) yields a tensor with dimensions (a1,a2,b1,b2). We call this the local style (L-style). In contrast, QuTiP uses Tensors formatted in global style (G-style) as (a1,b1,a2,b2).*)


MyBlockDiagonalMatrix[ops_]:=Fold[ArrayFlatten[{{#,0},{0,#2}}]&,ops[[1]],ops[[2;;]]];


ReshuffleTensorGStyle[op_]:=Module[{dims,perm1,perm2,perm},
dims=Dimensions[op];
perm1=Range[1,Length[dims]/2];
perm2=Range[Length[dims]/2+1,Length[dims]];
perm=Flatten[Transpose[{perm1,perm2}]];
Return[TensorTranspose[op,perm]];
]

ReshuffleTensorLStyle[op_]:=Module[{dims,perm1,perm2,perm},
dims=Dimensions[op];
perm1=Range[Length[dims]][[1;;;;2]];
perm2=Range[Length[dims]][[2;;;;2]];
perm=Join[perm1,perm2];
Return[TensorTranspose[op,perm]];
];


PTraceGStyle[op_,sel_]:=TensorContract[op,Table[{x,x+Length[Dimensions[op]]/2},{x,sel}]];
PTraceLStyle[op_,sel_]:=TensorContract[op,Table[{2*x-1,2*x},{x,sel}]];


(* ::Input::Initialization:: *)
TensorProductGStyle[ops_]:=ReshuffleTensorGStyle[TensorProduct@@ops];

TensorUnflattenGStyle[op_,n_,d_]:=ArrayReshape[op,ConstantArray[d,2*n]];
TensorUnflattenGStyle[op_,dims_]:=ArrayReshape[op,dims];

TensorFlattenGStyle[op_]:=ArrayReshape[op,{Times @@Dimensions[op][[;;;;2]],Times @@Dimensions[op][[;;;;2]]}];
TensorFlattenLStyle[op_]:=Flatten[op,{Range[1,Length[Dimensions[op]],2],Range[1,Length[Dimensions[op]],2]+1}];

PermuteOpLStyle[op_,perm_]:=Module[{perm1,perm2},
perm1=Range[1,Length[Dimensions[op]],2][[perm]];
perm2=Range[2,Length[Dimensions[op]],2][[perm]];
Return[TensorTranspose[op,Flatten[Transpose[{perm1,perm2}]]]];
]
RotateOpLStyle[op_,nRot_]:=PermuteOpLStyle[op,RotateLeft[Range[Length[Dimensions[op]]/2 ],nRot]];

PermuteOpGStyle[op_,perm_]:=Module[{dims},
dims=Dimensions[op];
Return[TensorTranspose[op,Join[perm,perm+Length[dims]/2]]];
]

RotateOpGStyle[op_,nRot_]:=PermuteOpGStyle[op,RotateLeft[Range[Length[Dimensions[op]]/2 ],nRot]];

GlobalizeOp[op_,n_]:=TensorProduct[op,TensorProduct@@ConstantArray[IdentityMatrix[Length[op]],n-1]]//ReshuffleTensorGStyle;

GlobalizeAndRotateOp[op_,n_]:=Table[RotateOpGStyle[GlobalizeOp[op,n],i],{i,0,n-1}];


(* ::Input::Initialization:: *)
GeneratePaulis[n_]:=Method[{},
Global`\[Sigma]xList=GlobalizeAndRotateOp[\[Sigma]x,n];
Global`\[Sigma]yList=GlobalizeAndRotateOp[\[Sigma]y,n];
Global`\[Sigma]zList=GlobalizeAndRotateOp[\[Sigma]z,n];

Global`\[Sigma]pList=GlobalizeAndRotateOp[\[Sigma]p,n];
Global`\[Sigma]mList=GlobalizeAndRotateOp[\[Sigma]m,n];

Global`\[Sigma]xListFlat=TensorFlattenGStyle/@Global`\[Sigma]xList;
Global`\[Sigma]yListFlat=TensorFlattenGStyle/@Global`\[Sigma]yList;
Global`\[Sigma]zListFlat=TensorFlattenGStyle/@Global`\[Sigma]zList;
Global`\[Sigma]pListFlat=TensorFlattenGStyle/@Global`\[Sigma]pList;
Global`\[Sigma]mListFlat=TensorFlattenGStyle/@Global`\[Sigma]mList;


Global`\[CapitalSigma]xG=Total[Global`\[Sigma]xListFlat]/2;
Global`\[CapitalSigma]yG=Total[Global`\[Sigma]yListFlat]/2;
Global`\[CapitalSigma]zG=Total[Global`\[Sigma]zListFlat]/2;

Global`\[CapitalSigma]pG=Total[Global`\[Sigma]pListFlat];
Global`\[CapitalSigma]mG=Total[Global`\[Sigma]mListFlat];

Global`\[CapitalSigma]totG=Global`\[CapitalSigma]xG . Global`\[CapitalSigma]xG+Global`\[CapitalSigma]yG . Global`\[CapitalSigma]yG+Global`\[CapitalSigma]zG . Global`\[CapitalSigma]zG;
]


(* ::Subsection:: *)
(*Tests*)


testOp=RandomReal[{-1,1},{2,2,3,3,4,4}];
ReshuffleTensorLStyle[ReshuffleTensorGStyle[testOp]]-testOp


(* ::Section:: *)
(*Legacy stuff*)


(* ::Input::Initialization:: *)
(*SpinToComputational[j_,mj_]:=Flatten[Sum[Quiet[ClebschGordan[{1,m1},{1,m2},{j,mj}]]*KroneckerProduct[UnitVector[3,2-m1],UnitVector[3,2-m2]],{m1,{-1,0,1}},{m2,{-1,0,1}}]];
LocalSpinsToTensor[x_]:=Apply[TensorProduct,Table[UnitVector[3,2-mj],{mj,x}]];
SpinToTensor[x_]:=Sum[x[[Key[key]]]*LocalSpinsToTensor[key],{key,Keys[x]}];*)


End[]

EndPackage[]
