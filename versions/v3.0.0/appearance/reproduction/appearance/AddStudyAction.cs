using System;
using System.Linq;
using Mono.Cecil;
using Mono.Cecil.Cil;

public static class AddStudyAction {
    public static void Main(string[] args) {
        try { var resolver=new DefaultAssemblyResolver(); resolver.AddSearchDirectory(System.IO.Path.GetDirectoryName(args[0])); var lib=AssemblyDefinition.ReadAssembly(args[0],new ReaderParameters { AssemblyResolver=resolver });
        var module=lib.MainModule;
        var helper=AssemblyDefinition.ReadAssembly(args[1]).MainModule.Types.Single(t=>t.Name=="StudyMaterials").Methods.Single(m=>m.Name=="Apply");
        var parent=module.Types.Single(t=>t.Name=="BaseFPSAgentController");
        var target=module.Types.Single(t=>t.Name=="LocobotFPSAgentController");
        var action=new MethodDefinition("SetStudyAlbedo", MethodAttributes.Public|MethodAttributes.HideBySig,module.TypeSystem.Void);
        target.Methods.Add(action);
        action.Parameters.Add(new ParameterDefinition("objectId",ParameterAttributes.None,module.TypeSystem.String));
        foreach (var name in new string[]{"r","g","b"}) action.Parameters.Add(new ParameterDefinition(name,ParameterAttributes.None,module.TypeSystem.Single));
        var il=action.Body.GetILProcessor();
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Ldarg_1);
        il.Emit(OpCodes.Call,parent.Methods.Single(m=>m.Name=="getSimObjectFromId" && m.Parameters.Count==1));
        for(int k=1;k<4;k++) il.Emit(OpCodes.Ldarg,action.Parameters[k]);
        il.Emit(OpCodes.Call,module.ImportReference(helper));
        il.Emit(OpCodes.Ret);
        var geom=new MethodDefinition("GetStudyPhysicsSignature",MethodAttributes.Public|MethodAttributes.HideBySig,module.TypeSystem.Void);
        target.Methods.Add(geom);
        var g=geom.Body.GetILProcessor();
        g.Emit(OpCodes.Ldarg_0);
        g.Emit(OpCodes.Call,module.ImportReference(helper.DeclaringType.Methods.Single(m=>m.Name=="PhysicsSignature")));
        g.Emit(OpCodes.Ret);
        if(args.Length>3 && args[3]=="audit") {
            var sweepHelper=helper.DeclaringType.Methods.Single(m=>m.Name=="CardinalSweep");
            var sweep=new MethodDefinition("StudyCardinalSweep",MethodAttributes.Public|MethodAttributes.HideBySig,module.TypeSystem.Void);
            sweep.Parameters.Add(new ParameterDefinition("centers",ParameterAttributes.None,module.ImportReference(sweepHelper.Parameters[1].ParameterType)));
            target.Methods.Add(sweep);
            var gen=sweep.Body.GetILProcessor();
            gen.Emit(OpCodes.Ldarg_0);
            gen.Emit(OpCodes.Ldarg_1);
            gen.Emit(OpCodes.Call,module.ImportReference(sweepHelper));
            gen.Emit(OpCodes.Ret);
        }
        lib.Write(args[2]); } catch (Exception ex) { Console.Error.WriteLine(ex.GetType().FullName + " " + ex.Message); Console.Error.WriteLine(ex.StackTrace); Environment.ExitCode=1; }
    }
}



