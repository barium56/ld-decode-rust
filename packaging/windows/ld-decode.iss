; Inno Setup script for ld-decode-windows_<version>_<arch>_setup.exe.
;
;   iscc /DAppVersion=0.8.0 /DArch=x86_64 /DSourceDir=<stage> /DOutDir=<out> /DReleasesApi=<url> packaging\windows\ld-decode.iss
;
; Installs ld-decode.exe, ld-decode-update.exe and the window (ld-decode-gui.exe
; with its _internal folder) with a Start Menu entry, optionally adds the folder
; to PATH, and writes the package marker that makes ld-decode-update update
; through this installer (silently, see crates/ld-decode-update/src/install.rs).
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Arch
  #define Arch "x86_64"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\stage"
#endif
#ifndef OutDir
  #define OutDir "."
#endif
#ifndef ReleasesApi
  #define ReleasesApi "https://api.github.com/repos/barium56/ld-decode-rust/releases"
#endif

[Setup]
AppId={{2E4B6A8D-5C1F-4E7A-9B3D-1D0C0DEC0DE8}
AppName=ld-decode-rust
AppVersion={#AppVersion}
AppVerName=ld-decode-rust {#AppVersion}
AppPublisher=ld-decode-rust
AppPublisherURL=https://github.com/barium56/ld-decode-rust
AppSupportURL=https://github.com/barium56/ld-decode-rust/issues
AppUpdatesURL=https://github.com/barium56/ld-decode-rust/releases
DefaultDirName={autopf}\ld-decode-rust
DefaultGroupName=ld-decode-rust
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\ld-decode-rust.ico
OutputDir={#OutDir}
OutputBaseFilename=ld-decode-windows_{#AppVersion}_{#Arch}_setup
SetupIconFile=..\icons\ld-decode-rust.ico
Compression=lzma2/max
SolidCompression=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
ChangesEnvironment=yes
#if Arch == "arm64"
ArchitecturesAllowed=arm64
ArchitecturesInstallIn64BitMode=arm64
#else
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#endif

[Tasks]
Name: "addtopath"; Description: "Add ld-decode to the PATH (Command Prompt and PowerShell)"
Name: "desktopicon"; Description: "Desktop icon for the ld-decode-rust window"; Flags: unchecked

[InstallDelete]
; The GUI's Python and Qt files of the version being replaced: files a newer
; build no longer has would stay behind otherwise.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; Excludes: "ld-decode-package.json"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\icons\ld-decode-rust.ico"; DestDir: "{app}"; Flags: ignoreversion

[UninstallDelete]
; Written by WriteMarker in [Code].
Type: files; Name: "{app}\ld-decode-package.json"

[Icons]
; The AppUserModelID is the one ld-decode-gui sets, so a pinned taskbar entry keeps its icon.
Name: "{group}\ld-decode-rust"; Filename: "{app}\ld-decode-gui.exe"; WorkingDir: "{userdocs}"; AppUserModelID: "ld-decode-rust.gui"
Name: "{autodesktop}\ld-decode-rust"; Filename: "{app}\ld-decode-gui.exe"; WorkingDir: "{userdocs}"; AppUserModelID: "ld-decode-rust.gui"; Tasks: desktopicon
Name: "{group}\ld-decode Command Prompt"; Filename: "{cmd}"; Parameters: "/K ""set ""PATH={app};%PATH%"" && ld-decode --help"""; WorkingDir: "{userdocs}"; IconFilename: "{app}\ld-decode-rust.ico"
Name: "{group}\Check for ld-decode updates"; Filename: "{app}\ld-decode-update.exe"; Parameters: "--pause"; IconFilename: "{app}\ld-decode-rust.ico"
Name: "{group}\Uninstall ld-decode-rust"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\ld-decode-gui.exe"; Description: "Open ld-decode-rust"; Flags: postinstall nowait skipifsilent

[Code]
const
  EnvKeyUser = 'Environment';
  EnvKeySystem = 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';

function EnvRoot: Integer;
begin
  if IsAdminInstallMode then Result := HKEY_LOCAL_MACHINE else Result := HKEY_CURRENT_USER;
end;

function EnvKey: String;
begin
  if IsAdminInstallMode then Result := EnvKeySystem else Result := EnvKeyUser;
end;

function SamePath(A, B: String): Boolean;
begin
  Result := CompareText(RemoveBackslashUnlessRoot(Trim(A)), RemoveBackslashUnlessRoot(Trim(B))) = 0;
end;

function PathHas(Paths, Dir: String): Boolean;
var
  Rest, Item: String;
  P: Integer;
begin
  Result := False;
  Rest := Paths;
  while Rest <> '' do begin
    P := Pos(';', Rest);
    if P = 0 then begin Item := Rest; Rest := ''; end
    else begin Item := Copy(Rest, 1, P - 1); Delete(Rest, 1, P); end;
    if SamePath(Item, Dir) then begin Result := True; Exit; end;
  end;
end;

procedure EnvAddPath(Dir: String);
var
  Paths: String;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Paths) then Paths := '';
  if PathHas(Paths, Dir) then Exit;
  if (Paths <> '') and (Copy(Paths, Length(Paths), 1) <> ';') then Paths := Paths + ';';
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Paths + Dir);
end;

procedure EnvRemovePath(Dir: String);
var
  Paths, Rest, Item, Kept: String;
  P: Integer;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Paths) then Exit;
  Rest := Paths;
  Kept := '';
  while Rest <> '' do begin
    P := Pos(';', Rest);
    if P = 0 then begin Item := Rest; Rest := ''; end
    else begin Item := Copy(Rest, 1, P - 1); Delete(Rest, 1, P); end;
    if (Item <> '') and not SamePath(Item, Dir) then begin
      if Kept <> '' then Kept := Kept + ';';
      Kept := Kept + Item;
    end;
  end;
  if Kept <> Paths then RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Kept);
end;

procedure WriteMarker;
var
  Arch: String;
begin
  Arch := '{#Arch}';
  SaveStringToFile(ExpandConstant('{app}\ld-decode-package.json'),
    '{"version": "{#AppVersion}", "package": "windows-setup", "arch": "' + Arch +
    '", "releases_api": "{#ReleasesApi}"}' + #13#10, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    WriteMarker;
    if WizardIsTaskSelected('addtopath') then EnvAddPath(ExpandConstant('{app}'));
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then EnvRemovePath(ExpandConstant('{app}'));
end;
