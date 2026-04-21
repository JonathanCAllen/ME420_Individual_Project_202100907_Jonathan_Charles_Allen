// --- DESIGNMODELER 2025 AUTOMATION: C-DOMAIN & SPLIT LINES ONLY ---

var p = agb.GetXYPlane();
var sk = p.NewSketch();
sk.Name = "Structured_Domain";

// Domain Dimensions (in mm, matching your 1000mm chord)
var radius = 7500.0;
var wake_length = 15000.0;
var chord = 1000.0; 
var le_split_x = 100.0; // 100mm offset into the airfoil

// 1. Draw Outer Domain Boundaries
sk.Line(0, radius, wake_length, radius);           
sk.Line(wake_length, -radius, 0, -radius);         
sk.Line(wake_length, radius, wake_length, -radius); 
sk.ArcCtrEdge(0, 0, 0, radius, 0, -radius);        

// 2. Draw Internal Split Lines for Mapped Meshing
sk.Line(le_split_x, radius, le_split_x, -radius); 
sk.Line(chord, radius, chord, -radius);            
sk.Line(chord, 0.0, wake_length, 0.0);             
sk.Line(0.0, 0.0, -radius, 0.0);                   

agb.Regen();
agb.Print("SUCCESS: C-Domain and 100mm offset split lines generated.");
